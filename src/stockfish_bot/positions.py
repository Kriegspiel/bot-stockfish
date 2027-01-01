"""Bounded particle filter over chess positions consistent with a player's view."""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any

import chess

from stockfish_bot.belief import (
    BeliefState,
    opponent_material_counts,
    parse_move,
    visible_board,
)
from stockfish_bot.evidence import Event, check_direction

# Only a subset needs expensive engine analysis. Keep extra alternatives so
# that uncommon observations on the next turn have a chance to survive.
POOL_SIZE = 64
OPENING_PLIES = 14


def latest_move(belief: BeliefState) -> Event | None:
    return next((e for e in reversed(belief.events) if e.move_done), None)


def rejected_moves(belief: BeliefState) -> tuple[chess.Move, ...]:
    failed = []
    for event in reversed(belief.events):
        if event.move_done:
            break
        if event.ours and event.uci and (move := parse_move(event.uci)):
            failed.append(move)
    return tuple(failed)


def _excluded_pawn_square(belief: BeliefState, end: int | None = None) -> int:
    """A no-tries call before a capture rules out a pawn as the capturer."""
    if belief.ruleset == "berkeley":
        return 0
    stop = len(belief.events) if end is None else end
    moves = (belief.events[i] for i in range(stop - 1, -1, -1) if belief.events[i].move_done)
    capture = next(moves, None)
    if not capture or capture.ours or capture.capture_square is None:
        return 0
    prior = next(moves, None)
    if prior and prior.ours and (prior.pawn_tries == 0 or prior.has_pawn_capture is False):
        return chess.BB_SQUARES[capture.capture_square]
    return 0


def runner_square(belief: BeliefState, end: int | None = None) -> chess.Square | None:
    """Fastest possible pawn run after an enemy capture near promotion."""
    quiet = 0
    for i in range((len(belief.events) if end is None else end) - 1, -1, -1):
        event = belief.events[i]
        if not event.move_done:
            continue
        if event.capture_square is not None:
            if event.ours or _excluded_pawn_square(belief, i + 1):
                return None
            rank = chess.square_rank(event.capture_square)
            distance = rank if belief.color else 7 - rank
            if distance in (1, 2) and quiet <= distance:
                return event.capture_square + (-8 if belief.color else 8) * quiet
            return None
        if not event.ours:
            quiet += 1
            if quiet > 2:
                break
    return None


def pawn_tries(board: chess.Board) -> int:
    # Promotions share a route. Count legal en passant but exclude pinned pawns.
    return len({(m.from_square, m.to_square) for m in board.generate_legal_captures(board.pawns)})


def _matches_calls(board: chess.Board, event: Event) -> bool:
    checkers = board.checkers_mask()
    if bool(checkers) != bool(event.checks):
        return False
    if checkers:
        king = board.king(board.turn)
        if king is None:
            return False
        if event.checks == ("CHECK_DOUBLE",):
            if checkers.bit_count() != 2:
                return False
        elif sorted(check_direction(s, king) for s in chess.scan_forward(checkers)) != sorted(event.checks):
            return False
    if event.has_pawn_capture is not None:
        return any(board.generate_legal_captures(board.pawns)) == event.has_pawn_capture
    return event.pawn_tries is None or pawn_tries(board) == event.pawn_tries


def _matches_capture(board: chess.Board, move: chess.Move, event: Event) -> bool:
    if not board.is_capture(move):
        return event.capture_square is None
    square = move.to_square
    if board.is_en_passant(move):
        square += -8 if board.turn else 8
    kind = "PAWN" if board.piece_type_at(square) == chess.PAWN else "PIECE"
    return square == event.capture_square and event.captured_kind in (None, kind)


def _children(board: chess.Board, event: Event, rng: random.Random, quota: int, preferred: chess.Move | None):
    if event.ours:
        move = parse_move(event.uci or "")
        if not move:
            return
        legal = board.is_legal(move)
        if not event.move_done:
            if not legal:
                yield board
            return
        moves = [move] if legal else []
    elif event.capture_square is not None:
        targets = chess.BB_SQUARES[event.capture_square]
        if board.ep_square is not None:
            targets |= chess.BB_SQUARES[board.ep_square]
        moves = list(board.generate_legal_moves(to_mask=targets))
    else:
        moves = list(board.generate_legal_moves(to_mask=~board.occupied))
    rng.shuffle(moves)
    if preferred is not None and preferred in moves:
        moves.remove(preferred)
        moves.insert(0, preferred)
    for move in moves:
        if not _matches_capture(board, move, event):
            continue
        child = board.copy(stack=False)
        child.push(move)
        if not _matches_calls(child, event):
            continue
        if not any(child.generate_legal_moves()) or child.is_insufficient_material():
            continue
        child.clear_stack()
        # Wild 16 has no standard chess fifty-move claim.
        child.halfmove_clock = 0
        yield child
        quota -= 1
        if quota <= 0:
            return


def _key(board: chess.Board) -> tuple:
    return (
        board.pawns,
        board.knights,
        board.bishops,
        board.rooks,
        board.queens,
        board.kings,
        board.occupied_co[chess.WHITE],
        board.castling_rights,
        board.ep_square,
    )


def _advance(
    boards: list[chess.Board],
    event: Event,
    color: chess.Color,
    rng: random.Random,
    limit: int = POOL_SIZE,
    *,
    runner: chess.Square | None = None,
) -> list[chess.Board]:
    rng.shuffle(boards)
    quota = max(2, (limit + len(boards) - 1) // len(boards))
    # A breadth-first pass keeps several parents represented even on quiet
    # turns when almost every continuation matches the observation.
    streams = []
    favor_push = True
    for board in boards:
        if (board.turn == color) != event.ours:
            continue
        preferred = None
        if runner is not None and board.pieces_mask(chess.PAWN, not color) & chess.BB_SQUARES[runner]:
            # Preserve both a quick promotion and unrelated quiet replies.
            if favor_push:
                target = runner + (-8 if color else 8)
                promotion = chess.QUEEN if chess.BB_BACKRANKS & chess.BB_SQUARES[target] else None
                preferred = chess.Move(runner, target, promotion)
            favor_push = not favor_push
        streams.append(_children(board, event, rng, quota, preferred))
    unique = {}
    while streams and len(unique) < limit:
        active = []
        for stream in streams:
            child = next(stream, None)
            if child is not None:
                unique[_key(child)] = child
                if len(unique) == limit:
                    break
                active.append(stream)
        streams = active
    return list(unique.values())


def _visible_matches(board: chess.Board, visible: chess.Board, color: chess.Color, remaining: int) -> bool:
    own = board.occupied_co[color]
    return (
        board.turn == color
        and board.occupied_co[not color].bit_count() == remaining
        and own == visible.occupied_co[color]
        and all(board.pieces_mask(p, color) == visible.pieces_mask(p, color) for p in chess.PIECE_TYPES)
    )


def _restore(snapshot: Mapping[str, Any] | None, event_count: int) -> tuple[list[chess.Board], int]:
    if not snapshot:
        return [], 0
    cursor = snapshot.get("position_cursor")
    fens = snapshot.get("positions")
    if not isinstance(fens, list) or not isinstance(cursor, int) or not 0 <= cursor <= event_count:
        return [], 0
    boards = []
    for fen in fens[:POOL_SIZE]:
        if isinstance(fen, str) and (board := visible_board(fen)) is not None and board.is_valid():
            boards.append(board)
    return boards, cursor if boards else 0


def track_positions(belief: BeliefState, snapshot: Mapping[str, Any] | None) -> tuple[str, ...]:
    visible = visible_board(belief.visible_fen)
    if visible is None or visible.king(belief.color) is None:
        return ()
    remaining, pawns = opponent_material_counts(opponent=not belief.color, material_summary=belief.material_summary)
    boards, cursor = _restore(snapshot, len(belief.events))
    if sum(event.move_done for event in belief.events[cursor:]) > 6:
        # A stale checkpoint must not trigger an unbounded replay.
        boards = []
    seed = f"{belief.game_id}|{belief.visible_fen}|{len(belief.events)}"
    rng = random.Random(seed)
    if not boards and sum(e.move_done for e in belief.events) <= 6:
        boards = [chess.Board()]
    prior = boards
    for index, event in enumerate(belief.events[cursor:], cursor):
        if not boards:
            break
        prior = boards
        runner = runner_square(belief, index) if not event.ours and event.capture_square is None else None
        boards = _advance(boards, event, belief.color, rng, runner=runner)

    # Early contradictions often have very few explanations. Replay a
    # wider opening tree once before relaxing any historical constraints.
    if (
        not boards
        and 0 < len(belief.events) <= 20
        and (belief.seconds_left is None or belief.seconds_left >= 10)
        and (plies := sum(e.move_done for e in belief.events)) <= OPENING_PLIES
    ):
        # Keep the original search through seven plies. Halve its width
        # for longer histories and leave the recovery RNG untouched if
        # the extra replay finds no explanation.
        extended = plies > 7 or len(belief.events) > 10
        replay = random.Random(seed) if extended else rng
        width = 256 if extended else 512
        boards = [chess.Board()]
        for event in belief.events:
            boards = _advance(boards, event, belief.color, replay, limit=width)
            if not boards:
                break
        if len(boards) > POOL_SIZE:
            boards = replay.sample(boards, POOL_SIZE)

    last = latest_move(belief)
    failed = rejected_moves(belief)
    excluded = _excluded_pawn_square(belief)
    boards = [
        b
        for b in boards
        if _visible_matches(b, visible, belief.color, remaining)
        and not (b.pawns & excluded)
        and b.pieces_mask(chess.PAWN, not belief.color).bit_count() <= pawns
        and (last is None or _matches_calls(b, last))
        and not any(b.is_legal(m) for m in failed)
    ]
    if not boards:
        # Finite samples can miss the real continuation. Rebuild from the
        # visible pieces and latest evidence, then resume legal transitions.
        boards = _recover(belief, visible, remaining, pawns, prior, rng)
    return tuple(b.fen(en_passant="fen") for b in boards)


def _place(
    board: chess.Board,
    color: chess.Color,
    piece: int,
    squares: int,
    rng: random.Random,
    weights: tuple[float, ...],
    preferred: int = 0,
) -> bool:
    available = squares & ~board.occupied & chess.BB_ALL
    if not available:
        return False
    if available & preferred and rng.random() < 0.85:
        square = rng.choice(list(chess.scan_forward(available & preferred)))
    else:
        choices = list(chess.scan_forward(available))
        mass = [weights[s] + 0.001 for s in choices]
        square = rng.choices(choices, weights=mass)[0]
    board.set_piece_at(square, chess.Piece(piece, color))
    return True


def _recover(
    belief: BeliefState, visible: chess.Board, remaining: int, pawns: int, prior: list[chess.Board], rng: random.Random
) -> list[chess.Board]:
    """Repair sample depletion. These boards explain current calls, not necessarily the entire history."""
    us = belief.color
    enemy = not us
    last = latest_move(belief)
    if last and last.ours:
        return []
    failed = rejected_moves(belief)
    actions = [m for uci in belief.legal_actions if (m := parse_move(uci))]
    visible.turn = us
    visible.ep_square = None
    visible.castling_rights = 0
    for square in chess.scan_forward(visible.occupied_co[enemy]):
        visible.remove_piece_at(square)
    for move in actions:
        if visible.is_castling(move):
            corner = chess.square(7 if move.to_square > move.from_square else 0, 0 if us else 7)
            visible.castling_rights |= chess.BB_SQUARES[corner] & visible.rooks
    king = visible.king(us)
    safe = sum(chess.BB_SQUARES[s] for s in chess.SQUARES if not visible.is_attacked_by(us, s))
    if not safe or not remaining or not actions:
        return []
    pawn_targets = 0
    for move in actions:
        if visible.piece_type_at(move.from_square) == chess.PAWN and move.from_square % 8 != move.to_square % 8:
            pawn_targets |= chess.BB_SQUARES[move.to_square]
    required = []
    excluded = _excluded_pawn_square(belief)
    if last and last.capture_square is not None:
        required.append(chess.BB_SQUARES[last.capture_square])
    if last and last.pawn_capture_available and not any(target & pawn_targets for target in required):
        required.append(pawn_targets)

    # A promotion isn't announced. A file, rank or knight check can prove
    # that a nominal pawn must instead be a promoted piece.
    checkers = []
    if last and last.checks and last.checks != ("CHECK_DOUBLE",):
        for direction in last.checks:
            ray = sum(
                chess.BB_SQUARES[s]
                for s in chess.SQUARES
                if check_direction(s, king) == direction and not chess.between(s, king) & visible.occupied
            )
            if not ray:
                return []
            if not any(ray & target and target.bit_count() == 1 for target in required):
                required.append(ray)
            if direction == "CHECK_KNIGHT":
                checkers.append((chess.KNIGHT,))
            elif direction in ("CHECK_RANK", "CHECK_FILE"):
                checkers.append((chess.ROOK, chess.QUEEN))
            elif not ray & chess.BB_PAWN_ATTACKS[us][king]:
                checkers.append((chess.BISHOP, chess.QUEEN))
    # If our pieces guard the capture square, the enemy king cannot be
    # there either. Leave room for a piece, including a hidden promotion.
    pieces_needed = max(len(checkers), 1 if excluded & ~safe else 0)
    if pieces_needed >= remaining:
        return []
    pawns = min(pawns, remaining - 1 - pieces_needed)

    standard = [chess.QUEEN, chess.ROOK, chess.ROOK, chess.BISHOP, chess.BISHOP, chess.KNIGHT, chess.KNIGHT]
    result = {}
    for _ in range(128):
        board = visible.copy(stack=False)
        donor = rng.choice(prior) if prior else None
        npawns = min(pawns, donor.pieces_mask(chess.PAWN, enemy).bit_count()) if donor else pawns
        if belief.ruleset == "berkeley" and (donor is None or rng.random() < 0.5):
            # Sample a plausible inventory without replacement when the referee
            # gives no capture types. Preserve donors on the other repairs.
            npawns = min(pawns, sum(rng.sample([1] * 8 + [0] * 7, remaining - 1)))
        count = remaining - 1 - npawns
        inventory = (
            [donor.piece_type_at(s) for s in chess.scan_forward(donor.occupied_co[enemy] & ~donor.kings & ~donor.pawns)]
            if donor
            else standard.copy()
        )
        rng.shuffle(inventory)
        # There may be more than seven non-pawn pieces after promotions.
        inventory = (inventory + standard + [chess.QUEEN] * 8)[:count]
        for index, possibilities in enumerate(checkers):
            match = next((j for j in range(index, count) if inventory[j] in possibilities), None)
            if match is None:
                inventory[index] = rng.choice(possibilities)
            else:
                inventory[index], inventory[match] = inventory[match], inventory[index]
        inventory.extend([chess.PAWN] * npawns + [chess.KING])
        rng.shuffle(inventory)
        for i, piece in enumerate(inventory):
            options = required[i] if i < len(required) else chess.BB_ALL
            if piece == chess.KING:
                options &= safe
                weights = belief.opponent_king
            elif piece == chess.PAWN:
                options &= ~(chess.BB_BACKRANKS | excluded)
                weights = belief.opponent_pawns
            else:
                weights = belief.opponent_pieces
            preferred = donor.pieces_mask(piece, enemy) if donor else 0
            if not _place(board, enemy, piece, options, rng, weights, preferred):
                break
        else:
            if not board.is_valid() or (last and not _matches_calls(board, last)):
                continue
            if any(board.is_legal(move) for move in failed) or not any(board.is_legal(move) for move in actions):
                continue
            result[_key(board)] = board
            if len(result) == 16:
                break
    return list(result.values())
