"""Kriegspiel conversion when only the enemy king remains.

Use a bitboard of possible king locations, independent of the sampled boards.
Following Ciancarini and Favini's progress search, evaluate the least favorable
referee answer, with an extra turn of lookahead in small endings. A refused
king move gives information without granting the opponent a reply.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import chess

from stockfish_bot.belief import BeliefState, parse_move, visible_board
from stockfish_bot.evidence import check_direction


def _near(mask: int) -> int:
    sides = chess.shift_left(mask) | chess.shift_right(mask)
    return sides | chess.shift_up(mask | sides) | chess.shift_down(mask | sides)


def _control(board: chess.Board) -> int:
    attacks = 0
    for square in chess.scan_forward(board.occupied):
        attacks |= board.attacks_mask(square)
    return attacks


def _checks(board: chess.Board, target: int) -> tuple[str, ...]:
    sources = board.attackers_mask(board.turn, target)
    return tuple(sorted(check_direction(sq, target) for sq in chess.scan_forward(sources)))


def _blocked(board: chess.Board, move: chess.Move) -> int:
    # The enemy king can't already occupy any of our attacked squares.
    # It can obstruct a pawn push or make a king approach illegal.
    source = chess.BB_SQUARES[move.from_square]
    if source & board.kings:
        return chess.BB_KING_ATTACKS[move.to_square]
    if source & board.pawns:
        return chess.between(move.from_square, move.to_square) | chess.BB_SQUARES[move.to_square]
    return 0


def _positions(belief: BeliefState, board: chess.Board) -> tuple[int, Counter[str]]:
    """Undo our moves to the last capture, then filter and advance the kings."""
    cursor = board
    replies = []
    repeats = Counter()
    waiting = False
    current = board.board_fen()
    kings = chess.BB_ALL
    # An older or incomplete suffix may overestimate uncertainty. It can never
    # justify discounting a possible king on the strength of a soft prior.
    for event in reversed(belief.events[-256:]):
        if not event.ours:
            if not event.move_done or waiting or event.checks:
                return 0, repeats
            if event.capture_square is not None:
                kings = chess.BB_SQUARES[event.capture_square]
                break
            waiting = True
            continue
        if waiting != event.move_done:
            break
        if event.capture_square is not None:
            # Our last capture left them with a bare king, possibly in check.
            replies.append((cursor, event, 0))
            kings &= ~(cursor.occupied | _near(cursor.kings))
            break
        move = parse_move(event.uci) if event.uci else None
        if not move or cursor.is_castling(move):
            break
        before = cursor
        if event.move_done:
            piece = cursor.piece_at(move.to_square)
            if not piece or cursor.piece_at(move.from_square):
                break
            before = cursor.copy(stack=False)
            before.remove_piece_at(move.to_square)
            before.set_piece_at(move.from_square, chess.Piece(chess.PAWN, board.turn) if move.promotion else piece)
            if before.occupied == board.occupied and before.board_fen() == current:
                repeats[event.uci] += 1
        if not event.move_done and _blind_pawn_try(belief, before, move):
            continue
        if not before.is_pseudo_legal(move):
            break
        replies.append((cursor, event, _blocked(before, move)))
        cursor = before
        waiting = False

    if not (replies and replies[-1][1].capture_square is not None):
        kings &= ~(cursor.occupied | _control(cursor))
    for after, event, blocked in reversed(replies):
        if not event.move_done:
            kings &= blocked
            continue
        kings &= ~(blocked | after.occupied)
        control = _control(after)
        if event.checks:
            checks = tuple(sorted(event.checks))
            matches = 0
            for sq in chess.scan_forward(kings & control):
                given = _checks(after, sq)
                if given == checks or (checks == ("CHECK_DOUBLE",) and len(given) == 2):
                    matches |= chess.BB_SQUARES[sq]
            kings = matches
        else:
            kings &= ~control
        kings = _near(kings) & ~(control | after.occupied)
    return kings, repeats


_EDGE = chess.BB_FILE_A | chess.BB_FILE_H | chess.BB_BACKRANKS
_CENTER = chess.BB_CENTER | _near(chess.BB_CENTER)
_DISTANCE = tuple(tuple(chess.square_distance(a, b) for b in chess.SQUARES) for a in chess.SQUARES)


def _cost(board: chess.Board, kings: int) -> float:
    """Drive the king to a small region on the edge and approach in support."""
    n = kings.bit_count()
    king = chess.msb(board.kings)
    distance = sum(map(_DISTANCE[king].__getitem__, chess.scan_forward(kings))) / n
    cost = 3 * n + 2 * (kings & _CENTER).bit_count() - (kings & _EDGE).bit_count()
    cost += distance * 2
    cost -= bool(chess.BB_KING_ATTACKS[king] & (board.rooks | board.queens))
    return cost


@dataclass(slots=True)
class _Result:
    risk: int  # 0 safe, 1 minor loss, 2 major loss or stalemate, 3 always rejected
    cost: float
    worst: int = 0
    retry: bool = False
    support_distance: int = 0


def _evaluate(board: chess.Board, kings: int, move: chess.Move) -> _Result:
    refused = kings & _blocked(board, move)
    legal = kings & ~refused
    if not legal:
        return _Result(3, 0)
    after = board.copy(stack=False)
    after.push(move)
    after.turn = board.turn
    control = _control(after)
    # An undefended occupied square is a legal escape by capture.
    trapped = legal & ~_near(chess.BB_ALL & ~control)
    mates = trapped & control
    exposed = after.occupied & ~control
    hanging = exposed & (after.rooks | after.queens) & _near(legal)
    danger = (trapped & ~control) | (legal & _near(hanging))
    if danger:
        # In some initial positions no move can protect the lone rook from
        # every possible king. Break equal risks by approaching to defend it.
        distance = _DISTANCE[chess.msb(after.kings)]
        farthest = max(map(distance.__getitem__, chess.scan_forward(hanging)), default=8)
        return _Result(2, danger.bit_count() / kings.bit_count(), support_distance=farthest)
    losses = legal & _near(exposed)
    if legal == mates:
        return _Result(0, -1000 if refused else -2000)

    # Referee replies distinguish the checking directions. For each reply
    # union all enemy king moves since their quiet destinations are hidden.
    groups = {(): legal & ~control}
    for sq in chess.scan_forward(legal & control & ~mates):
        checks = _checks(after, sq)
        groups[checks] = groups.get(checks, 0) | chess.BB_SQUARES[sq]
    worst = _Result(0, _cost(board, refused), refused, True) if refused else _Result(0, -1)
    for group in groups.values():
        reply = _near(group) & ~(control | after.occupied)
        if reply:
            cost = _cost(after, reply)
            if cost > worst.cost:
                worst = _Result(0, cost, reply)
    if losses:
        return _Result(1, 100 * losses.bit_count() / kings.bit_count() + worst.cost)
    return worst


def _blind_pawn_try(belief: BeliefState, board: chess.Board, move: chess.Move) -> bool:
    return (
        belief.ruleset == "berkeley"
        and board.piece_type_at(move.from_square) == chess.PAWN
        and bool(chess.BB_PAWN_ATTACKS[belief.color][move.from_square] & chess.BB_SQUARES[move.to_square])
    )


def _forced_mate(
    board: chess.Board, moves: Iterable[chess.Move], turns: int
) -> tuple[int, chess.Move] | None:
    """Find a short mate with only one possible quiet reply at each step."""
    best = None
    for move in moves:
        board.push(move)
        if turns == 1 and not board.is_check():
            board.pop()
            continue
        replies = board.generate_legal_moves()
        reply = next(replies, None)
        if reply is None and board.is_check():
            board.pop()
            return 1, move
        if turns > 1 and reply and next(replies, None) is None and not board.is_capture(reply):
            board.push(reply)
            finish = _forced_mate(board, board.generate_legal_moves(), turns - 1)
            board.pop()
            if finish:
                # Keep the first equally short line and look only for faster ones.
                turns = finish[0]
                best = turns + 1, move
        board.pop()
    return best


def rank_lone_king(belief: BeliefState) -> tuple[str, ...] | None:
    """Order only the offered moves, or defer to ordinary search."""
    side = belief.material_summary.get("black" if belief.color else "white")
    count = side.get("pieces_remaining") if isinstance(side, dict) else None
    if type(count) is not int or count != 1:
        return None
    board = visible_board(belief.visible_fen)
    actions = tuple(dict.fromkeys(belief.legal_actions))
    if (
        board is None
        or not actions
        or board.turn != belief.color
        or board.occupied_co[not belief.color]
        or board.kings.bit_count() != 1
        or not (board.queens | board.rooks)
    ):
        return None
    kings, repeats = _positions(belief, board)
    if not kings:
        return None
    moves = {}
    deferred = []
    for uci in actions:
        move = parse_move(uci)
        # Berkeley still offers diagonal attempts when only the king remains.
        # They can never succeed, and carry no information about the king.
        if move and _blind_pawn_try(belief, board, move):
            deferred.append(uci)
            continue
        if not move or not board.is_pseudo_legal(move) or board.is_castling(move):
            return None
        moves[uci] = move

    if not moves:
        return None

    # The runner consumes one ordered list. Each subsequent attempt is needed
    # only if every previous one failed, which narrows the possible kings.
    search = (
        board.occupied.bit_count() <= 4
        and len(moves) <= 48
        and (belief.seconds_left is None or belief.seconds_left >= 10)
    )
    plan = []
    while moves:
        order = _rank(board, kings, moves, repeats, search)
        if search and kings.bit_count() == 1:
            # Only a unique square deduced from referee evidence makes a
            # full board available. A singleton engine sample is insufficient.
            exact = board.copy(stack=False)
            exact.set_piece_at(chess.msb(kings), chess.Piece(chess.KING, not board.turn))
            roots = (moves[u] for u in order if exact.is_legal(moves[u]))
            if exact.is_valid() and (finish := _forced_mate(exact, roots, 3)):
                first = finish[1].uci()
                order.remove(first)
                order.insert(0, first)
        move = moves.pop(order[0])
        refused = kings & _blocked(board, move)
        if not refused or refused == kings:
            return tuple(plan + order + deferred)
        plan.append(order[0])
        kings = refused
        search = False
    return tuple(plan + deferred)


def _rank(
    board: chess.Board, kings: int, moves: dict[str, chess.Move], repeats: Counter[str], search: bool
) -> list[str]:
    ratings = {}
    for uci, move in moves.items():
        result = _evaluate(board, kings, move)
        if result.worst or result.risk == 1:
            result.cost += 100 * repeats[uci]
        if result.worst and repeats[uci] >= 2:
            # A harmless shuttle can be the only move that saves every pawn.
            # Consider risking lesser material before repeating it a third
            # time. A forced mate has no remaining reply and stays first.
            result.risk = 1
        ratings[uci] = result

    def score(uci: str) -> tuple[int, float, int, int, str, int, str]:
        result = ratings[uci]
        # A promotion suffix sorts bishops first. On the same safe route,
        # prefer the stronger piece only after comparing worst replies.
        promotion = 0 if result.risk else moves[uci].promotion or 0
        return (
            result.risk,
            result.cost,
            repeats[uci] if result.risk else 0,
            result.support_distance,
            uci[:4],
            -promotion,
            uci,
        )

    order = sorted(moves, key=score)
    if not search:
        return order
    # Continuation costs are nonnegative. Stop when even a mate on the
    # following turn could no longer change the best move.
    best = float("inf")
    for uci in order:
        result = ratings[uci]
        if not result.worst or result.cost > best:
            break
        child = board.copy(stack=False)
        if not result.retry:
            child.push(moves[uci])
            child.turn = board.turn
        continuation = 500
        attempts = moves.values() if result.retry else child.generate_pseudo_legal_moves()
        for attempt in attempts:
            step = _evaluate(child, result.worst, attempt)
            if not step.risk:
                continuation = min(continuation, max(0, step.cost))
                if not continuation:
                    break
        result.cost += continuation
        best = min(best, result.cost)
    return sorted(order, key=score)


def king_mobility_scores(board: chess.Board, moves: Mapping[chess.Move, str]) -> dict[str, float]:
    """Prefer mating nets to stalemate when a few enemy pawns might be blocked.

    With other enemy material still on the board a king's lack of escapes
    is only a warning. Use the friendly pieces to estimate the risk across
    possible locations, including ones missing from the finite sample.
    """
    possible = chess.BB_ALL & ~(board.occupied | _control(board))
    scores = {}
    for move, uci in moves.items():
        if board.is_castling(move) or not board.piece_at(move.from_square):
            continue
        before = possible & ~_blocked(board, move)
        after = board.copy(stack=False)
        after.push(move)
        control = _control(after)
        trapped = before & ~after.occupied & ~_near(chess.BB_ALL & ~control)
        mates = (trapped & control).bit_count()
        stalemates = (trapped & ~control).bit_count()
        scores[uci] = 55 * min(3, mates) - 400 * min(3, stalemates)
    return scores
