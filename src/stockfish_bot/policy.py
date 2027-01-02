"""Move ranking for the Stockfish Kriegspiel bot."""

from __future__ import annotations

import logging
import os
import random
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import chess
import chess.engine

from stockfish_bot.belief import (
    BeliefState,
    opponent_material_counts,
    parse_move,
    visible_board,
)
from stockfish_bot.endgame import king_mobility_scores, rank_lone_king
from stockfish_bot.evidence import check_direction
from stockfish_bot.positions import (
    OPENING_PLIES,
    latest_move,
    rejected_moves,
    runner_square,
    track_positions,
)

logger = logging.getLogger(__name__)
EngineFactory = Callable[[str], chess.engine.SimpleEngine]
_MATE_SCORE = 100000
_MATE_REWARD = 1800.0
PIECE_VALUES = {
    chess.PAWN: 100.0,
    chess.KNIGHT: 320.0,
    chess.BISHOP: 330.0,
    chess.ROOK: 500.0,
    chess.QUEEN: 900.0,
    chess.KING: 0.0,
}


@dataclass(frozen=True)
class Weights:
    """Kriegspiel root terms varied by offline paired matches."""

    capture: float = 0.65
    exposure: float = 0.8
    advance: float = 12.0
    recapture: float = 200.0
    retry: float = 65.0


@dataclass(frozen=True)
class StockfishConfig:
    stockfish_path: str = "/usr/local/bin/stockfish"
    enabled: bool = True
    sample_count: int = 4
    depth: int = 6
    time_limit_seconds: float = 0.05
    multipv: int = 8
    random_seed: int | None = None
    missing_multipv_margin: float = 50.0
    weights: Weights = Weights()

    @classmethod
    def from_env(cls) -> StockfishConfig:
        return cls(
            stockfish_path=os.environ.get("STOCKFISH_PATH", cls.stockfish_path).strip() or cls.stockfish_path,
            enabled=_bool_env("STOCKFISH_ENABLED", cls.enabled),
            sample_count=_int_env("STOCKFISH_SAMPLE_COUNT", cls.sample_count, minimum=1, maximum=32),
            depth=_int_env("STOCKFISH_DEPTH", cls.depth, minimum=1, maximum=30),
            time_limit_seconds=_float_env(
                "STOCKFISH_TIME_LIMIT_SECONDS", cls.time_limit_seconds, minimum=0.0, maximum=10.0
            ),
            multipv=_int_env("STOCKFISH_MULTIPV", cls.multipv, minimum=1, maximum=128),
            random_seed=_optional_int_env("STOCKFISH_RANDOM_SEED"),
            missing_multipv_margin=_float_env(
                "STOCKFISH_MISSING_MULTIPV_MARGIN", cls.missing_multipv_margin, minimum=0.0
            ),
        )


def ranked_actions(
    belief: BeliefState,
    *,
    config: StockfishConfig | None = None,
    engine_factory: EngineFactory | None = None,
) -> tuple[str, ...]:
    """Return candidate UCI moves ranked by sampled Stockfish analysis."""

    actions = tuple(dict.fromkeys(move for move in belief.legal_actions if isinstance(move, str)))
    if not actions:
        return ()

    config = config or StockfishConfig.from_env()
    if not config.enabled or (belief.seconds_left is not None and belief.seconds_left < 3):
        return fallback_ranked_actions(belief)
    if ending := rank_lone_king(belief):
        return ending

    if len(actions) == 1 or belief.positions == ():
        return fallback_ranked_actions(belief)

    engine_factory = engine_factory or _open_engine
    try:
        engine = engine_factory(config.stockfish_path)
    except (FileNotFoundError, PermissionError, OSError, chess.engine.EngineError) as exc:
        logger.warning("Stockfish unavailable; using fallback ranking: %s", exc)
        return fallback_ranked_actions(belief)

    try:
        ranked = ranked_actions_with_engine(belief, engine=engine, config=config)
    except (OSError, chess.engine.EngineError, chess.engine.EngineTerminatedError) as exc:
        logger.warning("Stockfish analysis failed; using fallback ranking: %s", exc)
        ranked = fallback_ranked_actions(belief)
    finally:
        try:
            engine.quit()
        except OSError, chess.engine.EngineError:
            pass
    return ranked


def ranked_actions_with_engine(
    belief: BeliefState,
    *,
    engine: Any,
    config: StockfishConfig,
    fallback: Sequence[str] | None = None,
) -> tuple[str, ...]:
    ending = rank_lone_king(belief)
    if ending:
        return ending
    # Keep the original tie order for all engine searches. A pin inferred
    # from a planned refusal only applies to the finished retry sequence.
    fallback = tuple(fallback or _fallback_order(belief))
    visible = visible_board(belief.visible_fen)
    if not visible or not fallback:
        return _defer_pinned_retries(belief, fallback)

    seed = config.random_seed
    if seed is None:
        seed = f"{belief.game_id}|{belief.ply}|{belief.visible_fen}|{belief.legal_actions}"
    # Use more hypotheses for cheap capture/exposure estimates than for UCI.
    samples = config.sample_count
    seconds = config.time_limit_seconds
    if belief.seconds_left is not None:
        if belief.seconds_left < 3:
            return _defer_pinned_retries(belief, fallback)
        samples = min(samples, 2 if belief.seconds_left < 10 else 8)
        seconds = min(seconds or 1, belief.seconds_left * 0.05 / samples)
    if belief.positions is None:
        belief = replace(belief, positions=track_positions(belief, None))
    runner = runner_square(belief)
    ample_time = belief.seconds_left is None or belief.seconds_left >= 10
    boards = sample_hypothesis_boards(belief, count=max(16, samples), rng=random.Random(seed), runner=runner)
    if not boards:
        return _defer_pinned_retries(belief, fallback)

    moves = {m: uci for uci in fallback if (m := parse_move(uci))}
    limit = chess.engine.Limit(depth=config.depth, time=seconds if seconds > 0 else None)
    outcomes = []
    outcome_boards = []
    reviews = []
    last_pawn = ample_time and visible.occupied.bit_count() == 2 and bool(
        visible.pawns & (chess.BB_RANK_7 if belief.color else chess.BB_RANK_2)
    )
    pawn_lines = {}
    mate_roots = set()
    evasions = []
    blocked = _promotion_blockers(visible, belief.color) if ample_time else 0
    threatened = [_attacked_queens(board) for board in boards]
    if sum(map(bool, threatened)) * 3 < len(boards):
        threatened = [0] * len(boards)
    # Sparse pools and positions where the queen is already under
    # pressure make a supposedly free exchange particularly unreliable.
    # In the two public-retry variants a small set of sampled defenders
    # is a poor reason to risk an unsupported queen on a disclosed square.
    cautious = belief.ruleset != "wild16" or len(boards) < 8 or any(threatened)
    for i, board in enumerate(boards):
        legal = [move for move in board.generate_legal_moves() if move in moves]
        if not legal:
            continue
        outcome_boards.append(board)
        scores = {}
        if i < samples:
            # Reserve time for a direct comparison only on boards where
            # MultiPV cannot report every legal root.
            review = ample_time and 2 <= config.multipv < len(legal) and (not seconds or seconds >= 0.02)
            first = replace(limit, time=seconds * 0.7) if review and seconds else limit
            replies = {} if blocked and not board.is_check() else None
            lines = _sample_scores(
                board=board,
                root_moves=legal,
                engine=engine,
                limit=first,
                multipv=config.multipv,
                replies=replies,
            )
            if last_pawn and lines:
                pawn_lines[board.board_fen()] = lines
            if ample_time and board.is_check():
                evasions.append(lines)
            # Small endings already check each legal move for mate in _tactics.
            if ample_time and board.occupied_co[not board.turn].bit_count() > 3:
                mate_roots.update(m for m, score in lines.items() if score == _MATE_SCORE - 1)
            scores = _relative_scores(lines, legal, config.missing_multipv_margin)
            # Credit one pawn tempo on this board only if the predicted
            # reply still permits a safe promotion behind our own piece.
            if replies:
                for move, reply in replies.items():
                    if chess.BB_SQUARES[move.from_square] & blocked and _opens_promotion(board, move, reply):
                        scores[move] += config.weights.advance
            if review and lines:
                reviews.append((len(outcomes), board, lines))
        outcomes.append(
            {moves[m]: (_tactics(board, m, config.weights, threatened[i], cautious), scores.get(m)) for m in legal}
        )
    if not outcomes:
        return _defer_pinned_retries(belief, fallback)
    last = latest_move(belief)
    mate_retries = {}
    confirmed = False
    for move in mate_roots:
        # A pawn call guarantees a capture opportunity. Require unanimity
        # before favoring a possible mate over that material.
        support = _mate_support(
            move,
            belief.positions,
            require_all=bool(last and last.pawn_capture_available),
            opening_ply=belief.ply - 1 if 1 < belief.ply <= OPENING_PLIES + 1 else None,
        )
        if 2 * support > len(belief.positions):
            _credit_mate(move, outcome_boards, outcomes)
            confirmed = True
        elif support:
            mate_retries[moves[move]] = move
    bonuses = _route_bonuses(belief, visible, moves, config.weights)
    if runner is not None and _has_runner(boards[0], runner):
        _cover_runner(boards[0], runner, moves, bonuses, config.weights)
    urgent_defense = False
    if ample_time:
        promotion_risks = _promotion_risks(boards, runner, moves)
        # If a rejected probe exhausts the pool, try alternatives that
        # covered the promotion before returning to the exposed routes.
        if promotion_risks:
            covered = {uci for uci, loss in promotion_risks.items() if not loss}
            fallback = tuple(sorted(fallback, key=covered.__contains__, reverse=True))
        for uci, penalty in promotion_risks.items():
            bonuses[uci] -= penalty
        mate_threats = _mate_threats(belief.positions, moves)
        urgent_defense = bool(promotion_risks or mate_threats)
        for uci, penalty in mate_threats.items():
            bonuses[uci] -= penalty
    if (
        cautious
        and visible.queens
        and last
        and not last.ours
        and last.captured_kind == "PIECE"
        and last.capture_square is not None
        and not (last.checks or last.pawn_capture_available or urgent_defense or mate_roots)
        and len(reviews) == samples >= 2
    ):
        for move, uci in moves.items():
            if (
                move.to_square == last.capture_square
                and visible.piece_type_at(move.from_square) == chess.QUEEN
                and _clear_queen_recapture(move, belief.positions, reviews)
            ):
                # Keep the normal tactical costs, but waive the blanket
                # penalty for capturing on a disclosed square.
                for board, row, danger in zip(outcome_boards, outcomes, threatened):
                    tactical = _tactics(board, move, config.weights, danger, cautious=False)
                    row[uci] = (tactical, row[uci][1])
    probes = {
        uci
        for move, uci in moves.items()
        if belief.ruleset == "berkeley"
        and visible.piece_type_at(move.from_square) == chess.PAWN
        and move.from_square % 8 != move.to_square % 8
        and not (last and not last.ours and last.capture_square == move.to_square)
    }
    if last and not last.ours and last.checks:
        king = visible.king(belief.color)
        king_steps = {uci for move, uci in moves.items() if move.from_square == king}
        # Compare flights with blind king captures only when every sample
        # requires a king move. Otherwise the retry cost can promote a
        # dangerous interposition over a tactical escape.
        if all(king_steps.issuperset(row) for row in outcomes):
            probes.update(
                uci
                for move, uci in moves.items()
                if uci in king_steps
                and move.to_square != last.capture_square
                and _along_checking_line(move, last.checks)
            )
            # If the plan exhausts the samples, try other king steps first.
            # Preserve the slots for blocks, recaptures and other pieces.
            steps = iter(sorted((uci for uci in fallback if uci in king_steps), key=probes.__contains__))
            fallback = tuple(next(steps) if uci in king_steps else uci for uci in fallback)
    plan = _attempt_plan(fallback, outcomes, bonuses, config.weights.retry, probes=probes)
    if reviews:
        second = replace(limit, time=seconds * 0.3) if seconds else limit
        changed, spare = _review_plan(engine, second, reviews, plan, outcomes, multipv=config.multipv)
        # A possible mate can already be the planned reply to a refusal.
        # Compare it directly where an earlier attempt would succeed.
        if mate_retries and not confirmed and len(reviews) == samples and spare:
            mate, used = _review_mate_retry(engine, second, reviews, plan, outcomes, mate_retries, spare)
            spare -= used
            if mate:
                _credit_mate(mate, outcome_boards, outcomes)
                changed = True
        # Check at most one material threat with the two spare searches.
        risk = None
        queen_review = not cautious and bool(visible.queens)
        first = chess.Move.from_uci(plan[0])
        rook_review = (
            visible.piece_type_at(first.from_square) == chess.ROOK
            and all(plan[0] in row for row in outcomes)
            and any(first in lines and board.is_capture(first) for _, board, lines in reviews)
        )
        quiet = not (last and (last.checks or last.capture_square is not None))
        # Attempts before the first legal UCI move have no engine
        # score, even when several tactical boards show a hanging major.
        checked = None
        if (
            spare >= 2
            and len(reviews) == samples
            and not (changed or confirmed or urgent_defense)
            and not (last and (last.checks or last.pawn_capture_available))
        ):
            checked = _review_unscored_major(engine, second, reviews, outcome_boards, outcomes, plan, config.multipv)
            if checked is None and mate_retries and quiet:
                checked = _guarded_check(engine, second, belief.positions, reviews, plan, mate_retries)
        # Avoid bringing a queen or rook off its home rank on the
        # strength of a speculative attack during development.
        home = chess.BB_RANK_1 if belief.color else chess.BB_RANK_8
        deployed = (visible.queens | visible.rooks) & ~home
        if checked is not None:
            plan = checked
        elif (
            spare >= 2
            and quiet
            and not (changed or mate_roots or urgent_defense or (last and last.pawn_capture_available))
            and visible.piece_type_at(first.from_square) == chess.PAWN
            and first.from_square % 8 == first.to_square % 8
            and not first.promotion
            and deployed
            and len(reviews) == samples
            and all(first in lines for _, _, lines in reviews)
            and all(plan[0] in row for row in outcomes)
        ):
            # Both routes must work throughout the tactical sample.
            # Keep the original plan as the fallback after a refusal.
            escapes = [
                move
                for move in moves
                if chess.BB_SQUARES[move.from_square] & deployed
                and all(move.uci() in row for row in outcomes)
            ]
            escape = _major_escape(engine, second, belief.positions, first, escapes, config.multipv, outcome_boards)
            if escape:
                plan = (escape,) + tuple(uci for uci in plan if uci != escape)
        elif spare >= 2 and queen_review and not rook_review:
            risk = _queen_risk(engine, second, outcome_boards, plan, outcomes)
        elif spare >= 2 and quiet:
            review_risk = _rook_risk if rook_review else _speculative_capture_risk
            risk = review_risk(engine, second, outcome_boards, plan[0], outcomes)
        if changed or risk:
            plan = _attempt_plan(fallback, outcomes, bonuses, config.weights.retry, probes=probes, risk=risk)
            if risk and rook_review:
                # Require a route for this rook on the dangerous board
                # and a real MultiPV line for it in the original sample.
                other = chess.Move.from_uci(plan[0])
                if (
                    other.from_square != first.from_square
                    or plan[0] not in outcomes[risk.positions[0]]
                    or not any(other in lines for _, _, lines in reviews)
                ):
                    plan = _attempt_plan(fallback, outcomes, bonuses, config.weights.retry, probes=probes)
            elif risk and not queen_review and any(risk.uci in row and plan[0] not in row for row in outcomes):
                # A single-board raid needs a replacement that works
                # wherever the original speculative move was legal.
                plan = _attempt_plan(fallback, outcomes, bonuses, config.weights.retry, probes=probes)
        if (
            quiet
            and spare >= 3
            and len(reviews) == samples
            and visible.occupied.bit_count() > 2
            and outcome_boards[0].occupied_co[not belief.color].bit_count() > 2
            and not (urgent_defense or mate_roots or (last and last.pawn_capture_available))
        ):
            # At most two spare searches went to earlier material reviews.
            plan = _review_blocked_raid(engine, second, plan, outcome_boards, reviews, outcomes)
        if (
            quiet
            and visible.rooks
            and visible.occupied.bit_count() > 2
            and len(reviews) == samples >= 2
            and not (mate_roots or urgent_defense or (last and last.pawn_capture_available))
        ):
            plan = _guard_rook_raid(belief.positions, plan, reviews, outcomes)
        if (
            quiet
            and visible.occupied.bit_count() == 2
            and (visible.queens or visible.rooks)
            and len(reviews) == samples >= 2
            and not (mate_roots or urgent_defense or (last and last.pawn_capture_available))
        ):
            plan = _guard_last_major(belief.positions, plan, [lines for _, _, lines in reviews], bonuses)
            # Earlier material reviews use at most two spare searches.
            # Keep one in reserve for the retry after a blocked slide.
            remaining, _ = opponent_material_counts(opponent=not belief.color, material_summary=belief.material_summary)
            if remaining == 2:
                plan = _guard_major_exchange(belief.positions, plan, reviews, bonuses)
                if spare >= 3 and not rejected_moves(belief):
                    plan = _last_blocker_retry(engine, second, belief.positions, plan)
    plan = _feasible_first(belief, visible, plan)
    if (
        len(pawn_lines) >= 2
        and not (urgent_defense or mate_roots or evasions)
        and last
        and not (last.ours or last.checks or last.pawn_capture_available or last.capture_square is not None)
        and len(belief.events) >= 2
    ):
        # One supporting tempo, only on the turn after pushing the last pawn.
        previous = belief.events[-2]
        if previous.ours and previous.move_done and previous.uci and previous.uci[2:4] == plan[0][:2]:
            plan = _escort_last_pawn(belief.positions, plan, pawn_lines)
    if len(evasions) >= 2 and last and not last.ours and last.checks:
        flights = {
            uci
            for move, uci in moves.items()
            if uci in king_steps
            and move.to_square != last.capture_square
            and check_direction(move.to_square, move.from_square) not in last.checks
        }
        # Count actual MultiPV lines, excluding a mate on the next reply.
        # Missing roots have an estimated score but did not earn a vote.
        preferred = {
            uci
            for move, uci in moves.items()
            if uci in flights
            and 2 * sum(move in lines and lines[move] > 1 - _MATE_SCORE for lines in evasions) > len(evasions)
        }
        plan = _flight_retries(plan, outcomes, flights, preferred)
    return _defer_pinned_retries(belief, plan)


def _clear_queen_recapture(
    move: chess.Move,
    positions: Sequence[str],
    reviews: Sequence[tuple[int, chess.Board, dict[chess.Move, float]]],
) -> bool:
    """Require agreement even when Stockfish sees different captors."""
    best = 0
    captors = set()
    for _, board, lines in reviews:
        if move not in lines or lines[move] <= -_MATE_SCORE / 2:
            return False
        deficit = max(lines.values()) - lines[move]
        if deficit > PIECE_VALUES[chess.PAWN]:
            return False
        if not deficit:
            best += 1
            captors.add(board.piece_type_at(move.to_square))
    if 2 * best <= len(reviews) or len(captors) < 2:
        return False
    for fen in positions:
        board = chess.Board(fen)
        if not board.is_legal(move) or board.piece_type_at(move.to_square) not in (
            chess.KNIGHT,
            chess.BISHOP,
            chess.ROOK,
            chess.QUEEN,
        ):
            return False
        board.push(move)
        if board.is_attacked_by(board.turn, move.to_square) or board.is_stalemate():
            return False
    return True


def _landing_balance(board: chess.Board, move: chess.Move) -> float | None:
    """Immediate exchange on the landing square, excluding terminal positions."""
    gain = _material_gain(board, move)
    after = board.copy(stack=False)
    after.push(move)
    if not any(after.generate_legal_moves()):
        return None
    replies = after.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])
    cost = max((_reply_gain(after, reply) for reply in replies), default=0)
    return gain - max(0, cost)


def _guard_rook_raid(
    positions: Sequence[str],
    plan: tuple[str, ...],
    reviews: Sequence[tuple[int, chess.Board, dict[chess.Move, float]]],
    outcomes: Sequence[Mapping[str, tuple[float, float | None]]],
) -> tuple[str, ...]:
    """Check a speculative back-rank capture against the remaining positions."""
    pending = list(reviews)
    for index, uci in enumerate(plan):
        if len(pending) < 2:
            return plan
        raid = chess.Move.from_uci(uci)
        legal = [(board, lines) for i, board, lines in pending if uci in outcomes[i]]
        scored = [(board, lines) for board, lines in legal if raid in lines]
        if any(
            board.piece_type_at(raid.from_square) == chess.ROOK
            and chess.square_rank(raid.to_square) == (7 if board.turn else 0)
            and board.is_capture(raid)
            for board, _ in scored
        ):
            break
        pending = [row for row in pending if uci not in outcomes[row[0]]]
    else:
        return plan

    if any(_material_gain(board, raid) >= PIECE_VALUES[chess.ROOK] for board, _ in legal):
        return plan
    if any(lines[raid] > _MATE_SCORE / 2 for _, lines in scored):
        return plan

    # Compare actual MultiPV lines within each search. Give up at most
    # the apparent prize, so on an empty square the alternative must tie or win.
    gaps = {}
    for move in scored[0][1]:
        if move == raid or any(move not in lines or lines[move] < -_MATE_SCORE / 2 for _, lines in scored):
            continue
        if all(lines[raid] - lines[move] <= _material_gain(board, raid) for board, lines in scored):
            gaps[move] = max(lines[raid] - lines[move] for _, lines in scored)
    if not gaps:
        return plan

    # Price a retry only where all earlier probes failed. Distinct
    # placements must show at least two outright losses of the rook.
    prefix = list(map(chess.Move.from_uci, plan[:index]))
    pool = {}
    for fen in positions:
        board = chess.Board(fen)
        if not any(board.is_legal(move) for move in prefix):
            pool[board.board_fen()] = board
    routes = {key for key, board in pool.items() if board.is_legal(raid)}
    balances = [_landing_balance(pool[key], raid) for key in routes]
    if None in balances or sum(balances) >= 0 or balances.count(-PIECE_VALUES[chess.ROOK]) < 2:
        return plan

    # Prefer the smallest worst engine deficit. Require coverage of every
    # rook route and reject a hanging piece even where the rook would fail.
    for move in sorted(gaps, key=gaps.get):
        values = {key: _landing_balance(board, move) for key, board in pool.items() if board.is_legal(move)}
        if any(value is None or value <= -PIECE_VALUES[chess.KNIGHT] for value in values.values()):
            continue
        if values.keys() >= routes and sum(values[key] for key in routes) >= sum(balances):
            other = move.uci()
            return (*plan[:index], other, *(u for u in plan[index:] if u != other))
    return plan


def _review_blocked_raid(
    engine: Any,
    limit: chess.engine.Limit,
    plan: tuple[str, ...],
    boards: Sequence[chess.Board],
    reviews: Sequence[tuple[int, chess.Board, dict[chess.Move, float]]],
    outcomes: Sequence[Mapping[str, tuple[float, float | None]]],
) -> tuple[str, ...]:
    """Compare a speculative major capture with the next retry after a refused slide."""
    if len(plan) < 3:
        return plan
    first, retry, other = map(chess.Move.from_uci, plan[:3])
    majors = (chess.ROOK, chess.QUEEN)
    if (
        first.from_square != retry.from_square
        or not chess.between(first.from_square, first.to_square) & chess.BB_SQUARES[retry.to_square]
        or boards[0].piece_type_at(first.from_square) not in majors
    ):
        return plan
    # Only hypotheses where the long slide failed can inform its retry.
    remaining = [i for i, row in enumerate(outcomes) if plan[0] not in row]
    supports = [i for i in remaining if plan[1] in outcomes[i]]
    if len(remaining) < 4 or len(supports) != 1:
        return plan
    witness = supports[0]
    if boards[witness].piece_type_at(retry.to_square) not in majors or plan[2] not in outcomes[witness]:
        return plan
    if 2 * sum(plan[2] in outcomes[i] for i in remaining) <= len(remaining):
        return plan
    # Check the existing MultiPV lines where both slides fail and
    # the alternative works. Missing scores give no support.
    support = False
    for index, _, lines in reviews:
        if index not in remaining or index == witness or plan[2] not in outcomes[index]:
            continue
        if (
            other not in lines
            or max(lines.values()) - lines[other] > 2 * PIECE_VALUES[chess.PAWN]
            or lines[other] < -_MATE_SCORE / 2
        ):
            return plan
        support = True
    if not support:
        return plan

    # Compare both moves on the one board with the capture, even
    # when it was missing from the initial engine sample.
    scores = _sample_scores(board=boards[witness], root_moves=[retry, other], engine=engine, limit=limit, multipv=2)
    if (
        len(scores) < 2
        or scores[retry] > _MATE_SCORE / 2
        or scores[other] < -_MATE_SCORE / 2
        or scores[retry] - scores[other] > PIECE_VALUES[chess.PAWN]
    ):
        return plan
    return (plan[0], plan[2], plan[1], *plan[3:])


def _escort_last_pawn(
    positions: Sequence[str], plan: tuple[str, ...], lines: Mapping[str, Mapping[chess.Move, float]]
) -> tuple[str, ...]:
    """Delay a risky straight promotion when Stockfish prefers a king approach."""
    push = chess.Move.from_uci(plan[0])
    if push.promotion != chess.QUEEN or push.from_square % 8 != push.to_square % 8:
        return plan
    # Use real, paired MultiPV scores. A missing promotion or an estimated
    # score after a review cannot establish a preference for the king.
    paired = {key: row for key, row in lines.items() if push in row}
    pawn = PIECE_VALUES[chess.PAWN]
    if len(paired) < 2 or any(row[push] >= -pawn for row in paired.values()):
        return plan

    boards = [chess.Board(fen) for fen in positions]
    losses = set()
    for board in boards:
        if not board.is_legal(push):
            return plan
        board.push(push)
        if not any(board.generate_legal_moves()):
            return plan
        taken = any(board.generate_legal_captures(to_mask=chess.BB_SQUARES[push.to_square]))
        board.pop()
        if taken:
            losses.add(board.board_fen())
    if len(losses) < 2:
        return plan

    distance = chess.square_manhattan_distance
    for uci in plan[1:]:
        move = chess.Move.from_uci(uci)
        if move.promotion or distance(move.to_square, push.to_square) >= distance(move.from_square, push.to_square):
            continue
        # Never average a tactical disaster away. Require at least one
        # rook-sized improvement and a second independent preference.
        rook = PIECE_VALUES[chess.ROOK]
        if any(
            row[move] < -_MATE_SCORE / 2 or max(row.values()) - row[move] >= rook
            for row in lines.values()
            if move in row
        ):
            continue
        margins = {
            key: row[move] - row[push] for key, row in paired.items() if move in row and row[move] > row[push]
        }
        if len(margins) < 2 or 2 * len(margins) < len(lines) or max(margins.values()) < rook:
            continue
        # If the queen can survive, require support in that case too.
        if len(losses) < len(boards) and losses.issuperset(margins):
            continue
        # Cover the promotion square or plausibly take enemy material.
        # Also require a lower capture rate across all legal placements.
        useful = chess.square_distance(move.to_square, push.to_square) == 1
        legal = danger = 0
        for board in boards:
            if board.is_legal(move):
                useful = useful or board.is_capture(move)
                legal += 1
                board.push(move)
                danger += any(board.generate_legal_captures(to_mask=chess.BB_SQUARES[push.from_square]))
                board.pop()
        if useful and 2 * legal > len(boards) and danger * len(boards) < len(losses) * legal:
            return (uci,) + tuple(other for other in plan if other != uci)
    return plan


def _last_blocker_retry(
    engine: Any, limit: chess.engine.Limit, positions: Sequence[str], plan: tuple[str, ...]
) -> tuple[str, ...]:
    """After a long slide fails, look for a safe capture of the last blocker."""
    first = chess.Move.from_uci(plan[0])
    path = chess.between(first.from_square, first.to_square)
    if not path or len(plan) < 3:
        return plan

    # The first refusal rules out every board where this route worked.
    # Start with the farthest remaining blocker so a nearer one will
    # cause another refusal instead of letting us stop short.
    blocked = []
    kings = 0
    for fen in positions:
        board = chess.Board(fen)
        enemy = board.occupied_co[not board.turn]
        kings |= board.kings & enemy
        if board.is_legal(first):
            continue
        target = path & enemy & ~board.kings
        if board.is_check() or enemy.bit_count() != 2 or not target:
            return plan
        blocked.append((board, chess.msb(target)))
    if not blocked:
        return plan
    witness, square = max(blocked, key=lambda pair: chess.square_distance(first.from_square, pair[1]))
    take = chess.Move(first.from_square, square)
    # The location of the blocker is better evidence than the king
    # paired with it. Respect possible defenders from the full pool.
    if kings & chess.BB_KING_ATTACKS[square] or take.uci() not in plan[2:]:
        return plan

    retry = chess.Move.from_uci(plan[1])
    for board, target in blocked:
        if target != square:
            continue
        if not board.is_legal(take) or not board.is_legal(retry) or board.is_capture(retry):
            return plan
        board.push(retry)
        if board.is_checkmate():
            return plan
        board.pop()
        board.push(take)
        if board.is_stalemate():
            return plan
        board.pop()

    scores = _sample_scores(board=witness, engine=engine, limit=limit, root_moves=[take, retry], multipv=2)
    if take not in scores or retry not in scores or scores[take] <= 0:
        return plan
    if scores[take] - scores[retry] < PIECE_VALUES[chess.QUEEN] - PIECE_VALUES[chess.ROOK]:
        return plan
    return (plan[0], take.uci()) + tuple(uci for uci in plan[1:] if uci != take.uci())


def _guard_last_major(
    positions: Sequence[str],
    plan: tuple[str, ...],
    lines: Sequence[Mapping[chess.Move, float]],
    bonuses: Mapping[str, float],
) -> tuple[str, ...]:
    """Keep our only major close to the king instead of chasing an inferred pawn."""
    take = chess.Move.from_uci(plan[0])
    if all(row.get(take) == max(row.values()) for row in lines) or any(
        row.get(take, 0) > _MATE_SCORE / 2 for row in lines
    ):
        return plan
    boards = [chess.Board(fen) for fen in positions]
    us = boards[0].turn
    guard = chess.BB_KING_ATTACKS[boards[0].king(us)]
    if not guard & chess.BB_SQUARES[take.from_square] or guard & chess.BB_SQUARES[take.to_square]:
        return plan

    # A hidden defender can cost all our mating material even when the
    # reconstructed positions agree on the target. Preserve bigger prizes,
    # immediate promotion defenses and any mate with the planned move.
    pawns = 0
    for board in boards:
        enemy = board.occupied_co[not us]
        if (
            not board.is_legal(take)
            or enemy.bit_count() <= 2
            or enemy & board.pawns & (chess.BB_RANK_2 if us else chess.BB_RANK_7)
            or board.piece_type_at(take.to_square) not in (None, chess.PAWN)
        ):
            return plan
        pawns += board.is_capture(take)
        board.push(take)
        if board.is_checkmate():
            return plan
        board.pop()
    if 2 * pawns <= len(boards):
        return plan

    # Move off the contested line. Count only actual MultiPV scores,
    # comparing each with its own search. Missing roots get no vote.
    guard &= ~chess.ray(take.from_square, take.to_square)
    best = None
    for uci in plan[1:]:
        move = chess.Move.from_uci(uci)
        if bonuses[uci] < 0 or move.from_square != take.from_square or not guard & chess.BB_SQUARES[move.to_square]:
            continue
        deficits = [max(row.values()) - row[move] for row in lines if move in row]
        if len(deficits) < 2 or 2 * len(deficits) < len(lines) or max(deficits) > PIECE_VALUES[chess.PAWN]:
            continue
        for board in boards:
            if not board.is_legal(move) or board.is_capture(move):
                break
            board.push(move)
            unsafe = board.is_attacked_by(board.turn, move.to_square) or board.is_stalemate()
            board.pop()
            if unsafe:
                break
        else:
            key = (len(deficits), -sum(deficits))
            if best is None or key > best[0]:
                best = (key, uci)
    if best is None:
        return plan
    return (best[1],) + tuple(uci for uci in plan if uci != best[1])


def _guard_major_exchange(
    positions: Sequence[str],
    plan: tuple[str, ...],
    reviews: Sequence[tuple[int, chess.Board, dict[chess.Move, float]]],
    bonuses: Mapping[str, float],
) -> tuple[str, ...]:
    """Keep the last major safe when an apparent capture usually loses it."""
    sample = reviews[0][1]
    king = sample.king(sample.turn)
    moves = [chess.Move.from_uci(u) for u in plan]
    index = next((i for i, move in enumerate(moves) if move.from_square != king), None)
    if index is None:
        return plan
    raid = moves[index]
    guard = chess.BB_KING_ATTACKS[king]
    if guard & chess.BB_SQUARES[raid.to_square]:
        return plan

    # A rejected king step rules out both the position and its UCI scores.
    def possible(board: chess.Board) -> bool:
        return not any(board.is_legal(step) for step in moves[:index])

    lines = {board.board_fen(): row for _, board, row in reviews if possible(board)}.values()
    if len(lines) < 2 or any(row.get(raid, 0) > _MATE_SCORE / 2 for row in lines):
        return plan
    if all(row.get(raid) == max(row.values()) for row in lines):
        return plan
    boards = {b.board_fen(): b for b in map(chess.Board, positions) if possible(b)}.values()
    losses = captures = 0
    for board in boards:
        if not board.is_legal(raid) or not board.occupied_co[not board.turn] & (board.rooks | board.queens):
            return plan
        balance = _landing_balance(board, raid)
        if balance is None:
            return plan
        captures += board.is_capture(raid)
        losses += balance < 0
    if not captures or 2 * losses <= len(boards):
        return plan

    # Require two real near-best lines and a king-guarded route on
    # every remaining board. An immediate equal trade is acceptable.
    for move in moves[index + 1 :]:
        if move.from_square != raid.from_square or not guard & chess.BB_SQUARES[move.to_square]:
            continue
        gaps = [max(row.values()) - row[move] for row in lines if move in row]
        if len(gaps) < 2 or 2 * len(gaps) < len(lines) or max(gaps) > PIECE_VALUES[chess.PAWN]:
            continue
        uci = move.uci()
        if bonuses[uci] < 0 or any(row.get(move, 0) < -_MATE_SCORE / 2 for row in lines):
            continue
        if all(
            board.is_legal(move) and (balance := _landing_balance(board, move)) is not None and balance >= 0
            for board in boards
        ):
            return plan[:index] + (uci,) + tuple(u for u in plan[index:] if u != uci)
    return plan


def _flight_retries(
    plan: tuple[str, ...],
    outcomes: Sequence[Mapping[str, tuple[float, float | None]]],
    flights: set[str],
    preferred: set[str],
) -> tuple[str, ...]:
    """After all samples fail, try a common escape before unsupported king steps."""
    if not preferred:
        return plan
    # Preserve every attempt that would succeed first on any sampled board.
    start = 1 + max(next(i for i, uci in enumerate(plan) if uci in row) for row in outcomes)
    order = list(plan)
    for i in range(start, len(order)):
        uci = order[i]
        if uci in preferred:
            order.insert(start, order.pop(i))
            start += 1
        elif uci not in flights or any(uci in row for row in outcomes):
            # Never cross a block, a recapture or another supported escape.
            start = i + 1
    return tuple(order)


def _has_runner(board: chess.Board, square: chess.Square) -> bool:
    pieces = board.queens | board.rooks if chess.BB_SQUARES[square] & chess.BB_BACKRANKS else board.pawns
    return bool(pieces & board.occupied_co[not board.turn] & chess.BB_SQUARES[square])


def _cover_runner(
    board: chess.Board,
    square: chess.Square,
    moves: Mapping[chess.Move, str],
    bonuses: dict[str, float],
    weights: Weights,
) -> None:
    """A quiet promotion is invisible. Intercept it or try the predicted recapture."""
    us = board.turn
    promoted = bool(chess.BB_BACKRANKS & chess.BB_SQUARES[square])
    for move in board.generate_legal_moves():
        if move not in moves:
            continue
        if move.to_square == square:
            bonuses[moves[move]] += weights.recapture
        elif not promoted:
            target = square + (-8 if us else 8)
            board.push(move)
            if move.to_square == target or (board.is_attacked_by(us, square) and board.is_attacked_by(us, target)):
                bonuses[moves[move]] += weights.recapture
            board.pop()


def _material_gain(board: chess.Board, move: chess.Move) -> float:
    captured = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
    gain = PIECE_VALUES.get(captured, 0)
    if move.promotion:
        gain += PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN]
    return gain


def _reply_gain(board: chess.Board, reply: chess.Move) -> float:
    """Net gain if the reply can immediately be recaptured on its landing square."""
    gain = _material_gain(board, reply)
    board.push(reply)
    if any(board.generate_legal_captures(to_mask=chess.BB_SQUARES[reply.to_square])):
        gain -= PIECE_VALUES[board.piece_type_at(reply.to_square)]
    board.pop()
    return gain


def _promotion_risks(
    boards: Sequence[chess.Board], runner: chess.Square | None, moves: Mapping[chess.Move, str]
) -> dict[str, float]:
    """Price a checking pawn or a recent runner one move from queening."""
    trail = chess.BB_SQUARES[runner] if runner is not None else 0
    losses = {}
    counts = {}
    for board in boards:
        rank = chess.BB_RANK_2 if board.turn else chess.BB_RANK_7
        pawns = board.pawns & board.occupied_co[not board.turn] & rank & (trail | board.checkers_mask())
        if not pawns:
            continue
        for move in board.generate_legal_moves():
            if move not in moves:
                continue
            uci = moves[move]
            gain = _material_gain(board, move)
            board.push(move)
            worst = max(
                (
                    _reply_gain(board, reply)
                    for reply in board.generate_legal_moves(from_mask=pawns)
                    if reply.promotion == chess.QUEEN
                ),
                default=0,
            )
            board.pop()
            counts[uci] = counts.get(uci, 0) + 1
            if worst > gain:
                losses[uci] = losses.get(uci, 0) + worst - gain
    # Average over the threats this attempt can actually answer. Distinguish
    # a proven defense on those boards from an unsupported blind attempt.
    if not losses:
        return {}
    return {uci: losses.get(uci, 0) / count for uci, count in counts.items()}


def _mate_support(
    move: chess.Move, positions: Sequence[str], *, require_all: bool, opening_ply: int | None = None
) -> int:
    """Check a Stockfish mate in one against the entire player-view pool."""
    mates = 0
    blocked = False
    replayed = opening_ply is not None
    placements = set()
    for fen in positions:
        board = chess.Board(fen)
        # A position rebuilt from the visible board starts its own
        # move count. Restrict the exception to intact opening histories.
        replayed = replayed and board.ply() == opening_ply
        if not board.is_legal(move):
            # A hidden blocker costs a retry. Count it against a
            # majority but never relax a pawn call or a check evasion.
            if (
                not replayed
                or require_all
                or board.is_check()
                or board.piece_type_at(move.from_square) not in (chess.BISHOP, chess.ROOK, chess.QUEEN)
                or not chess.between(move.from_square, move.to_square) & board.occupied
            ):
                return 0
            blocked = True
            continue
        board.push(move)
        if board.is_checkmate():
            mates += 1
            placements.add(board.board_fen())
        elif require_all or board.is_stalemate():
            return 0
    if blocked and (not replayed or 2 * mates <= len(positions)):
        return 0
    return mates if len(placements) >= 2 else 0


def _credit_mate(
    move: chess.Move, boards: Sequence[chess.Board], outcomes: list[dict[str, tuple[float, float | None]]]
) -> None:
    # A king can attack a defended square without being able to capture
    # there. Replace the exposure cost only on mating boards.
    uci = move.uci()
    for board, row in zip(boards, outcomes):
        if uci not in row:
            continue
        board.push(move)
        if board.is_checkmate():
            row[uci] = (_MATE_REWARD, row[uci][1])
        board.pop()


def _mate_threats(positions: Sequence[str], moves: Mapping[chess.Move, str]) -> dict[str, float]:
    """Catch mate threats that the small engine subsample can easily miss.

    Test captures beside our king and back-rank attacks, including quiet
    rook moves and promotions. Verify the exact reply after each defense.
    """
    threats = 0
    losses = {}
    for fen in positions:
        board = chess.Board(fen)
        if board.is_check():
            continue
        king = board.king(board.turn)
        targets = chess.BB_KING_ATTACKS[king] & board.occupied_co[board.turn]
        rank = chess.BB_RANKS[chess.square_rank(king)]
        if rank & chess.BB_BACKRANKS:
            targets |= rank
        board.push(chess.Move.null())
        replies = []
        for reply in board.generate_legal_moves(to_mask=targets):
            board.push(reply)
            if board.is_checkmate():
                replies.append(reply)
            board.pop()
        board.pop()
        if not replies:
            continue
        threats += 1
        for move in board.generate_legal_moves():
            if move not in moves:
                continue
            board.push(move)
            for reply in replies:
                if board.is_legal(reply):
                    board.push(reply)
                    mate = board.is_checkmate()
                    board.pop()
                    if mate:
                        uci = moves[move]
                        losses[uci] = losses.get(uci, 0) + 1
                        break
            board.pop()
    return {uci: 800.0 * count / threats for uci, count in losses.items()}


def sample_hypothesis_boards(
    belief: BeliefState,
    *,
    count: int,
    rng: random.Random,
    runner: chess.Square | None = None,
) -> tuple[chess.Board, ...]:
    fens = belief.positions if belief.positions is not None else track_positions(belief, None)
    if runner is None:
        return tuple(chess.Board(fen) for fen in rng.sample(fens, max(0, min(count, len(fens)))))
    # Reserve one existing UCI slot for the fastest plausible advance.
    boards = [chess.Board(fen) for fen in rng.sample(fens, len(fens))]
    for i, board in enumerate(boards):
        if _has_runner(board, runner):
            boards[0], boards[i] = board, boards[0]
            break
    return tuple(boards[: max(0, count)])


def _promotion_blockers(board: chess.Board, us: chess.Color) -> int:
    pawns = board.pawns & board.occupied_co[us]
    targets = chess.shift_up(pawns) & chess.BB_RANK_8 if us else chess.shift_down(pawns) & chess.BB_RANK_1
    return targets & board.occupied_co[us] & ~board.kings


def _opens_promotion(board: chess.Board, move: chess.Move, reply: chess.Move) -> bool:
    """Test the promotion after the blocker moves and Stockfish's reply."""
    target = move.from_square
    pawn = target + (-8 if board.turn else 8)
    line = board.copy(stack=False)
    line.push(move)
    if reply.to_square == move.to_square or not line.is_legal(reply):
        return False
    line.push(reply)
    promotion = chess.Move(pawn, target, promotion=chess.QUEEN)
    if not line.is_legal(promotion):
        return False
    line.push(promotion)
    return not line.is_stalemate() and not any(line.generate_legal_captures(to_mask=chess.BB_SQUARES[target]))


def _sample_scores(
    *,
    board: chess.Board,
    root_moves: list[chess.Move],
    engine: Any,
    limit: chess.engine.Limit,
    multipv: int,
    replies: dict[chess.Move, chess.Move] | None = None,
) -> dict[chess.Move, float]:
    """Keep only the roots Stockfish actually reported for this position."""
    result = engine.analyse(
        board,
        limit,
        root_moves=root_moves,
        multipv=min(max(1, multipv), len(root_moves)),
    )
    scores = {}
    for info in result if isinstance(result, list) else [result]:
        move = _pv_move(info)
        score = _engine_score(info, color=board.turn)
        if move in root_moves and score is not None:
            scores[move] = score
            if replies is not None and len(info["pv"]) >= 2 and isinstance(info["pv"][1], chess.Move):
                replies[move] = info["pv"][1]
    return scores


def _relative_scores(
    scores: Mapping[chess.Move, float], root_moves: Sequence[chess.Move], missing_multipv_margin: float
) -> dict[chess.Move, float]:
    """Compare actions within one world. A won world must not swamp a lost one."""
    if not scores:
        return {}
    best = max(scores.values())
    floor = min(scores.values()) - missing_multipv_margin
    return {move: max(-450.0, scores.get(move, floor) - best) for move in root_moves}


def _review_plan(
    engine: Any,
    limit: chess.engine.Limit,
    reviews: Sequence[tuple[int, chess.Board, dict[chess.Move, float]]],
    plan: Sequence[str],
    outcomes: list[dict[str, tuple[float, float | None]]],
    *,
    multipv: int = 2,
) -> tuple[bool, int]:
    """Review omitted moves and count unused comparison slots."""
    changed = False
    spare = 0
    for index, board, lines in reviews:
        row = outcomes[index]
        # Earlier refusals can make a later attempt the first legal one.
        uci = next(action for action in plan if action in row)
        move = chess.Move.from_uci(uci)
        if move in lines:
            spare += 1
            continue
        anchor = max(lines, key=lines.get)
        roots = [anchor, move]
        # A rook capture in one position can land on an empty square
        # here. Downgrading only the rook can send a queen into the same
        # attack on the strength of an equally optimistic estimate.
        if (
            multipv >= 3
            and uci == plan[0]
            and board.piece_type_at(move.from_square) == chess.ROOK
            and not board.is_capture(move)
        ):
            for queen in board.generate_legal_moves(from_mask=board.queens, to_mask=chess.BB_SQUARES[move.to_square]):
                if (
                    queen.uci() in row
                    and queen not in lines
                    and any(queen in scores and other.is_capture(queen) for _, other, scores in reviews)
                    and _major_exposed(board, queen, queen.to_square)
                ):
                    roots.append(queen)
                    break
        comparison = _sample_scores(board=board, root_moves=roots, engine=engine, limit=limit, multipv=len(roots))
        for candidate in roots[1:]:
            if candidate not in comparison or anchor not in comparison:
                continue
            uci = candidate.uci()
            # Never compare raw scores from different searches. An incomplete
            # second pass leaves the first estimate in place.
            measured = max(-450.0, comparison[candidate] - comparison[anchor])
            tactical, estimate = row[uci]
            if estimate is not None and measured < estimate:
                row[uci] = (tactical, measured)
                changed = True
    return changed, spare


def _review_mate_retry(
    engine: Any,
    limit: chess.engine.Limit,
    reviews: Sequence[tuple[int, chess.Board, dict[chess.Move, float]]],
    plan: Sequence[str],
    outcomes: list[dict[str, tuple[float, float | None]]],
    candidates: Mapping[str, chess.Move],
    spare: int,
) -> tuple[chess.Move | None, int]:
    """Check a minority mate already selected on some of the engine boards."""
    first = [next(uci for uci in plan if uci in outcomes[i]) for i, _, _ in reviews]
    # Candidates work on every board, so only one can be reached in a plan.
    move = next((candidates[uci] for uci in first if uci in candidates), None)
    if not move:
        return None, 0
    # An earlier attempt can itself be a weak move. Retain a clear
    # objection from the original search even if a head-to-head pair
    # would prefer the retry to that particular attempt.
    threshold = PIECE_VALUES[chess.QUEEN] - PIECE_VALUES[chess.ROOK]
    if any(move in lines and max(lines.values()) - lines[move] >= threshold for _, _, lines in reviews):
        return None, 0
    compare = [(board, chess.Move.from_uci(u)) for u, (_, board, _) in zip(first, reviews) if u != move.uci()]
    if not compare or len(compare) > spare:
        return None, 0
    for used, (board, earlier) in enumerate(compare, 1):
        pair = _sample_scores(board=board, root_moves=[earlier, move], engine=engine, limit=limit, multipv=2)
        if earlier not in pair or move not in pair:
            return None, used
        # Keep a faster mate and reject a swing as large as a queen
        # for a rook, the same threshold used for speculative captures.
        if pair[earlier] == _MATE_SCORE - 1 and pair[move] < pair[earlier]:
            return None, used
        if pair[earlier] - pair[move] >= threshold:
            return None, used
    return move, len(compare)


@dataclass(frozen=True)
class _CaptureRisk:
    uci: str
    positions: tuple[int, int]
    score: float


def _queen_risk(
    engine: Any,
    limit: chess.engine.Limit,
    boards: Sequence[chess.Board],
    plan: Sequence[str],
    outcomes: list[dict[str, tuple[float, float | None]]],
) -> _CaptureRisk | None:
    """Test a queen capture when two positions allow an immediate recapture."""
    first = {}
    for index, (board, row) in enumerate(zip(boards, outcomes)):
        uci = next(action for action in plan if action in row)
        move = chess.Move.from_uci(uci)
        us = board.turn
        if (
            board.piece_type_at(move.from_square) != chess.QUEEN
            or board.piece_type_at(move.to_square) not in (chess.PAWN, chess.KNIGHT, chess.BISHOP)
            or board.occupied_co[not us].bit_count() <= 2
            or board.is_pinned(us, move.from_square)
            or len(row) < 2
        ):
            continue
        board.push(move)
        exposed = not board.is_attacked_by(us, move.to_square) and any(
            board.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])
        )
        board.pop()
        if not exposed:
            continue
        # A single speculative defender must not overrule the engine mean.
        prior = first.setdefault(uci, index)
        if prior == index or board.board_fen() == boards[prior].board_fen():
            continue
        return _compare_capture(engine, limit, boards[prior], outcomes[prior], uci, (prior, index))
    return None


def _speculative_capture_risk(
    engine: Any,
    limit: chess.engine.Limit,
    boards: Sequence[chess.Board],
    uci: str,
    outcomes: list[dict[str, tuple[float, float | None]]],
) -> _CaptureRisk | None:
    """Check a major-piece raid that only one engine board permits."""
    move = chess.Move.from_uci(uci)
    majors = (chess.ROOK, chess.QUEEN)
    if boards[0].piece_type_at(move.from_square) not in majors:
        return None
    searched = [b for b, row in zip(boards, outcomes) if uci in row and row[uci][1] is not None]
    if len(searched) != 1 or searched[0].piece_type_at(move.to_square) not in majors:
        return None

    # A lucky sample can make a long route look like a free major piece.
    # Require two distinct empty landings and a legal reply taking us.
    quiet = [i for i, row in enumerate(outcomes) if uci in row and not boards[i].is_capture(move)]
    for i in quiet:
        board = boards[i]
        if len(outcomes[i]) < 2:
            continue
        board.push(move)
        attacked = any(board.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]))
        board.pop()
        if attacked:
            for j in quiet:
                if board.board_fen() != boards[j].board_fen():
                    return _compare_capture(engine, limit, board, outcomes[i], uci, (i, j))
    return None


def _rook_risk(
    engine: Any,
    limit: chess.engine.Limit,
    boards: Sequence[chess.Board],
    uci: str,
    outcomes: list[dict[str, tuple[float, float | None]]],
) -> _CaptureRisk | None:
    """Review a rook route open on every board if two quiet landings permit capture."""
    move = chess.Move.from_uci(uci)
    exposed = []
    contact = None
    for i, board in enumerate(boards):
        if board.is_capture(move):
            continue
        board.push(move)
        replies = board.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])
        attackers = {board.piece_type_at(reply.from_square) for reply in replies}
        board.pop()
        if not attackers:
            continue
        exposed.append(i)
        # Even a guarded rook can lose an exchange to a pawn. The king
        # can take only when the landing square really is undefended.
        if contact is None and len(outcomes[i]) > 1 and attackers.intersection((chess.PAWN, chess.KING)):
            contact = i
    if contact is not None:
        board = boards[contact]
        for j in exposed:
            if board.board_fen() != boards[j].board_fen():
                return _compare_capture(engine, limit, board, outcomes[contact], uci, (contact, j))
    return None


def _compare_capture(
    engine: Any,
    limit: chess.engine.Limit,
    board: chess.Board,
    row: Mapping[str, tuple[float, float | None]],
    uci: str,
    positions: tuple[int, int],
) -> _CaptureRisk | None:
    """Find and compare a legal alternative on the same board."""
    move = chess.Move.from_uci(uci)
    alternatives = [chess.Move.from_uci(u) for u in row if u != uci]
    best = _sample_scores(board=board, root_moves=alternatives, engine=engine, limit=limit, multipv=1)
    if not best:
        return None
    anchor = max(best, key=best.get)
    pair = _sample_scores(board=board, root_moves=[anchor, move], engine=engine, limit=limit, multipv=2)
    if move in pair and anchor in pair:
        swing = pair[move] - pair[anchor]
        if swing <= PIECE_VALUES[chess.ROOK] - PIECE_VALUES[chess.QUEEN]:
            return _CaptureRisk(uci, positions, max(-450.0, swing))
    return None


def _major_exposed(board: chess.Board, move: chess.Move, target: chess.Square) -> bool:
    threshold = PIECE_VALUES[chess.QUEEN] - PIECE_VALUES[chess.ROOK]
    gain = _material_gain(board, move)
    board.push(move)
    replies = board.generate_legal_captures(to_mask=chess.BB_SQUARES[target])
    loses = any(_reply_gain(board, reply) - gain >= threshold for reply in replies)
    board.pop()
    return loses


def _review_unscored_major(
    engine: Any,
    limit: chess.engine.Limit,
    reviews: Sequence[tuple[int, chess.Board, dict[chess.Move, float]]],
    boards: Sequence[chess.Board],
    outcomes: Sequence[Mapping[str, tuple[float, float | None]]],
    plan: tuple[str, ...],
    multipv: int,
) -> tuple[str, ...] | None:
    """Spend two spare searches on a risky route no engine board allows."""
    remaining = list(range(len(boards)))
    for index, uci in enumerate(plan):
        if any(uci in outcomes[i] for i, _, _ in reviews):
            break
        attempt = chess.Move.from_uci(uci)
        legal = [i for i in remaining if uci in outcomes[i]]
        pending = remaining
        remaining = [i for i in remaining if uci not in outcomes[i]]
        if len(legal) < 2 or boards[0].piece_type_at(attempt.from_square) not in (chess.QUEEN, chess.ROOK):
            continue
        danger = {}
        for i in legal:
            board = boards[i]
            if _major_exposed(board, attempt, attempt.to_square):
                danger[board.board_fen()] = board
                if len(danger) == 2:
                    break
        if len(danger) < 2:
            continue

        # Do not restore a board ruled out by an earlier refusal. The
        # replacement must work safely even where the original would fail.
        reported = {m for _, _, lines in reviews for m in lines if m.from_square == attempt.from_square}
        roots = [attempt]
        for move in sorted(reported, key=chess.Move.uci):
            if all(
                move.uci() in outcomes[i] and not _major_exposed(boards[i], move, move.to_square)
                for i in pending
            ):
                roots.append(move)
        if not 2 <= len(roots) <= multipv:
            continue

        # Pick the smallest worst shortfall from the best line on each
        # board. An extreme score on one cannot erase a loss on the other.
        threshold = PIECE_VALUES[chess.QUEEN] - PIECE_VALUES[chess.ROOK]
        gaps = {move: 0.0 for move in roots[1:]}
        for board in danger.values():
            scores = _sample_scores(board=board, root_moves=roots, engine=engine, limit=limit, multipv=len(roots))
            if len(scores) != len(roots):
                return plan
            best = max(scores.values())
            gaps = {
                move: max(gap, best - scores[move])
                for move, gap in gaps.items()
                if scores[move] - scores[attempt] >= threshold
            }
            if not gaps:
                return plan
        escape = min(gaps, key=gaps.get).uci()
        return plan[:index] + (escape,) + tuple(u for u in plan[index:] if u != escape)
    return None


def _guarded_check(
    engine: Any,
    limit: chess.engine.Limit,
    positions: Sequence[str],
    reviews: Sequence[tuple[int, chess.Board, dict[chess.Move, float]]],
    plan: tuple[str, ...],
    mates: Mapping[str, chess.Move],
) -> tuple[str, ...] | None:
    """Try a guarded check before a possible mate only where the mate fails."""
    index = next(i for i, uci in enumerate(plan) if uci in mates)
    attack = mates[plan[index]]
    if reviews[0][1].piece_type_at(attack.from_square) not in (chess.ROOK, chess.QUEEN):
        return None

    # A reported line only nominates a route. Price it on positions
    # where the preceding attempts failed and the original check loses.
    options = {
        move
        for _, board, lines in reviews
        for move in lines
        if move.from_square == attack.from_square
        and move != attack
        and board.gives_check(move)
        and board.attackers_mask(board.turn, move.to_square) & ~chess.BB_SQUARES[move.from_square]
    }
    if not options:
        return None
    earlier = [chess.Move.from_uci(u) for u in plan[:index]]
    pending = [b for b in map(chess.Board, positions) if not any(b.is_legal(move) for move in earlier)]
    # The minority mate candidate is legal throughout the pool. Require
    # a refusal of the new check wherever the original actually mates,
    # so the mating attempt remains next in line.
    for uci in plan[index + 1 :]:
        check = chess.Move.from_uci(uci)
        if check not in options:
            continue
        danger = {}
        saved = tried = 0
        for board in pending:
            if not board.is_legal(check):
                continue
            tried += 1
            board.push(attack)
            mate = board.is_checkmate()
            board.pop()
            guards = board.attackers_mask(board.turn, check.to_square) & ~chess.BB_SQUARES[check.from_square]
            if mate or not guards or not board.gives_check(check):
                break
            lost = _major_exposed(board, attack, attack.to_square)
            exposed = _major_exposed(board, check, check.to_square)
            saved += int(lost) - int(exposed)
            if lost and not exposed and len(danger) < 2:
                danger.setdefault(board.board_fen(), board)
        else:
            if 2 * tried <= len(pending) or saved < 2 or len(danger) < 2:
                continue
            for board in danger.values():
                scores = _sample_scores(board=board, root_moves=[attack, check], engine=engine, limit=limit, multipv=2)
                if len(scores) != 2 or scores[check] <= max(scores[attack], -_MATE_SCORE / 2):
                    return plan
            return plan[:index] + (uci,) + tuple(u for u in plan[index:] if u != uci)
    return None


def _major_escape(
    engine: Any,
    limit: chess.engine.Limit,
    positions: Sequence[str],
    push: chess.Move,
    escapes: Collection[chess.Move],
    multipv: int,
    samples: Sequence[chess.Board],
) -> str | None:
    """Check whether a pawn push leaves a stationary rook or queen hanging."""
    if not escapes:
        return None
    targets = sum(chess.BB_SQUARES[s] for s in {move.from_square for move in escapes})
    threshold = PIECE_VALUES[chess.QUEEN] - PIECE_VALUES[chess.ROOK]
    seen = {}
    pairs = {}
    for fen in positions:
        board = chess.Board(fen)
        if not board.is_legal(push):
            continue
        board.push(push)
        for reply in board.generate_legal_captures(to_mask=targets):
            gain = _reply_gain(board, reply)
            if gain < threshold:
                continue
            piece = board.piece_type_at(reply.from_square)
            prior = seen.setdefault((piece, reply), fen)
            if prior.partition(" ")[0] != fen.partition(" ")[0]:
                # Pawn capture announcements make these attacks easier to find.
                pairs.setdefault(reply, (piece == chess.PAWN, gain, prior, fen))
    if not pairs:
        return None
    threat = max(pairs, key=lambda move: pairs[move][:2])
    boards = [chess.Board(fen) for fen in pairs[threat][2:]]

    # Two favorable comparisons cannot justify increasing the number
    # of tactical boards where we lose the piece for little in return.
    before = sum(_major_exposed(board, push, threat.to_square) for board in samples)
    roots = [push]
    for move in escapes:
        if move.from_square != threat.to_square:
            continue
        if all(
            board.is_legal(move)
            and not board.is_attacked_by(
                not board.turn, move.to_square, board.occupied & ~chess.BB_SQUARES[move.from_square]
            )
            for board in boards
        ) and sum(_major_exposed(board, move, move.to_square) for board in samples) <= before:
            roots.append(move)
    if not 2 <= len(roots) <= multipv:
        return None

    # Each search must prefer the same escape by a clear margin over
    # the push. Never compare absolute scores from different searches.
    winner = None
    for board in boards:
        scores = _sample_scores(board=board, root_moves=roots, engine=engine, limit=limit, multipv=len(roots))
        if len(scores) != len(roots):
            return None
        best = max(scores, key=scores.get)
        if scores[best] - scores[push] < threshold or (winner and winner != best):
            return None
        winner = best
    return winner.uci()


def _attacked_queens(board: chess.Board) -> int:
    color = board.turn
    return sum(
        chess.BB_SQUARES[square]
        for square in chess.scan_forward(board.queens & board.occupied_co[color])
        if board.is_attacked_by(not color, square)
    )


def _tactics(
    board: chess.Board, move: chess.Move, weights: Weights, threatened: int = 0, cautious: bool = True
) -> float:
    """Captures disclose a square. Pawn tries make even a quiet sacrifice easy to find."""
    color = board.turn
    source, target = move.from_square, move.to_square
    captured = board.piece_type_at(target)
    if board.is_en_passant(move):
        captured = chess.PAWN
    reward = PIECE_VALUES.get(captured, 0)
    moved = move.promotion or board.piece_type_at(source)
    occupied = board.occupied & ~chess.BB_SQUARES[source]
    danger = board.attackers_mask(not color, target, occupied)
    protected = bool(board.attackers_mask(color, target, occupied) & occupied)
    # A capture discloses the destination, but the victim's exact type
    # is only a guess. A tiny pool can miss every potential defender.
    # Keep the ordinary exchange score against the last enemy piece.
    risk = 0
    if (
        cautious
        and moved == chess.QUEEN
        and captured
        and not protected
        and not move.promotion
        and board.occupied_co[not color].bit_count() > 2
        and not board.is_pinned(color, source)
    ):
        reward = min(reward, PIECE_VALUES[chess.BISHOP])
        risk = PIECE_VALUES[moved]
    score = weights.capture * reward - weights.exposure * risk
    if danger and moved != chess.KING:
        bargain = danger & (board.kings | board.pawns)
        contact = bool(captured or bargain or (moved in (chess.ROOK, chess.QUEEN) and board.is_check()))
        value = PIECE_VALUES[moved]
        if not protected and board.occupied_co[color].bit_count() == 2:
            # Losing the last source of mating material can only draw or lose.
            value *= 2
        if protected and moved in (chess.ROOK, chess.QUEEN) and board.is_check():
            # A king often guards the interposition square. Verify that it
            # can recapture, and price the actual attacker in this world.
            board.push(move)
            replies = board.generate_legal_captures(to_mask=chess.BB_SQUARES[target])
            value = max(0, max((_reply_gain(board, reply) for reply in replies), default=0))
            board.pop()
        elif protected:
            value = max(0, value - (100 if bargain else 320))
        score -= value * weights.exposure * (1 if contact else 0.425)
    # A pin, countercheck or capture can save a stationary queen.
    stationary = threatened & ~chess.BB_SQUARES[source]
    if stationary:
        # A checking slider already controls the blocking square.
        # An unrelated attack guessed after a king flight is less direct.
        flight = moved == chess.KING and board.is_check()
        board.push(move)
        loss = max(
            (
                PIECE_VALUES[board.piece_type_at(reply.to_square)]
                * (0.425 if flight and board.piece_type_at(reply.from_square) != chess.PAWN else 1)
                for reply in board.generate_legal_captures(to_mask=stationary)
            ),
            default=0,
        )
        score -= weights.exposure * loss
        board.pop()
    if board.occupied_co[not color].bit_count() <= 3:
        board.push(move)
        check = board.is_check()
        if not any(board.generate_legal_moves()):
            score = _MATE_REWARD if check else -1200
        elif board.is_insufficient_material():
            score = -800
        elif check:
            score += 65
        board.pop()
    return score


def _along_checking_line(move: chess.Move, checks: tuple[str, ...]) -> bool:
    # A king step along a checked rank or file can only take an adjacent
    # checker. A diagonal check could come from a pawn, allowing an escape
    # along the same diagonal without capturing anything.
    direction = check_direction(move.to_square, move.from_square)
    return direction in ("CHECK_FILE", "CHECK_RANK") and direction in checks


def _route_bonuses(
    belief: BeliefState, visible: chess.Board, moves: Mapping[chess.Move, str], weights: Weights
) -> dict[str, float]:
    """Tactical opportunities that can be inferred even if no sample represents them."""
    last = latest_move(belief)
    opponent = last if last and not last.ours else None
    previous = []
    costs = {}
    age = 0
    for event in reversed(belief.events):
        if event.move_done and not event.ours:
            age += 1
            if age > 3:
                break
        if event.ours and not event.move_done and event.uci:
            route = event.uci[:4]
            costs[route] = costs.get(route, 0) + 75 * (4 - age)
    for event in reversed(belief.events):
        if event.capture_square is not None or len(previous) == 8:
            break
        if event.ours and event.move_done and event.uci:
            previous.append(event.uci)
    rejected = {m.uci()[:4] for m in rejected_moves(belief)}
    remaining, pawns = opponent_material_counts(opponent=not belief.color, material_summary=belief.material_summary)
    mobility = {}
    only_pawns = belief.ruleset != "berkeley" and pawns == remaining - 1
    if (
        2 <= remaining <= 5
        and (only_pawns or (belief.ruleset != "wild16" and remaining <= 3))
        and visible.occupied.bit_count() > remaining
        and (visible.rooks or visible.queens)
        and not visible.occupied_co[not belief.color]
    ):
        mobility = king_mobility_scores(visible, moves)
        if not only_pawns:
            # A last piece can be pinned to its king. Penalize possible
            # stalemates less when the piece might still have a move.
            mobility = {uci: score * 0.5 for uci, score in mobility.items()}
    king = visible.king(belief.color)
    shelter = 0
    if king is not None and chess.BB_SQUARES[king] & chess.BB_BACKRANKS and remaining >= 2:
        flight = chess.BB_KING_ATTACKS[king] & ~chess.BB_BACKRANKS
        if not flight & ~visible.occupied and (visible.occupied & chess.BB_BACKRANKS).bit_count() <= 3:
            shelter = flight & visible.pawns
    bonuses = {}
    for move, uci in moves.items():
        piece = visible.piece_type_at(move.from_square)
        value = PIECE_VALUES.get(piece, 0)
        score = mobility.get(uci, 0.0)
        if not (opponent and opponent.checks):
            score -= costs.get(uci[:4], 0)
        if uci[:4] in rejected:
            score -= 2000
        if opponent and piece == chess.KING and _along_checking_line(move, opponent.checks):
            # Reward a successful capture separately from its retry cost.
            score += 190
        if opponent and opponent.capture_square == move.to_square:
            # Prefer a low-cost recapture. The opponent knows exactly
            # where to try the immediate reply even with no board view.
            score += weights.recapture - 0.28 * value
            if piece in (chess.PAWN, chess.KING):
                score += 160
        if move.promotion:
            score += 0.55 * PIECE_VALUES[move.promotion]
        if piece == chess.PAWN:
            if move.from_square % 8 != move.to_square % 8:
                if opponent and opponent.pawn_capture_available:
                    score += 190
                elif belief.ruleset == "berkeley":
                    # A successful diagonal is already rewarded as a capture
                    # by every supporting hypothesis. There is no referee hint.
                    score -= 40
                else:
                    score += 110
            elif chess.BB_SQUARES[move.from_square] & shelter:
                score += 135 if move.from_square % 8 in (0, 7) else 75
            rank = chess.square_rank(move.to_square)
            progress = rank if belief.color else 7 - rank
            score += weights.advance * max(0, progress - 2) ** 2
        elif not (opponent and opponent.checks):
            score -= 95 * previous.count(uci)
            if previous and previous[0] == uci[2:4] + uci[:2]:
                score -= 52
            if visible.is_castling(move):
                score += 45
        bonuses[uci] = score
    return bonuses


def _attempt_plan(
    fallback: Sequence[str],
    outcomes: list[dict[str, tuple[float, float | None]]],
    bonuses: Mapping[str, float],
    retry: float,
    *,
    probes: Collection[str] = (),
    risk: _CaptureRisk | None = None,
) -> tuple[str, ...]:
    """After a private rejection only boards on which that move failed remain."""
    remaining = list(fallback)
    plan = []
    witnesses = tuple(outcomes[i] for i in risk.positions) if risk else ()

    def value(uci: str) -> float:
        accepted = [row[uci] for row in outcomes if uci in row]
        bonus = bonuses.get(uci, 0.0)
        if not accepted:
            # Leave room for a high-value recapture or promotion missed
            # by the finite pool. Avoid probing every empty pawn diagonal.
            return bonus - (175 if bonus >= 200 else 1000)
        tactical = sum(t for t, _ in accepted) / len(accepted)
        analysed = [s for _, s in accepted if s is not None]
        engine = sum(analysed) / len(analysed) if analysed else -80
        # Use the measured loss only while both positions survive prior refusals.
        if risk and uci == risk.uci and all(any(row is w for row in outcomes) for w in witnesses):
            engine = min(engine, risk.score)
        retry_cost = retry * (1 - len(accepted) / len(outcomes))
        if uci in probes:
            # A blind capture can fail on nearly every board. Charge
            # expected refusals per success in the surviving sample.
            retry_cost *= len(outcomes) / len(accepted)
        return bonus + tactical + engine - retry_cost

    # Once every sample has failed, prefer the public fallback over
    # scores from refuted positions. Defer routes with material danger.
    def unsafe(uci: str) -> bool:
        risks = [row[uci][0] for row in outcomes if uci in row]
        return bool(risks) and sum(risks) / len(risks) < -400

    risky = {uci for uci in remaining if unsafe(uci)}
    while outcomes and remaining:
        best = max(remaining, key=value)
        remaining.remove(best)
        plan.append(best)
        outcomes = [row for row in outcomes if best not in row]
    return _distinct_routes(plan + sorted(remaining, key=risky.__contains__))


def _distinct_routes(actions: Sequence[str]) -> tuple[str, ...]:
    # Once a promotion route fails, every underpromotion there also fails.
    # Keep the full API list for callers but exhaust distinct choices first.
    routes = set()
    first, redundant = [], []
    for uci in actions:
        (redundant if uci[:4] in routes else first).append(uci)
        routes.add(uci[:4])
    return tuple(first + redundant)


def fallback_ranked_actions(belief: BeliefState) -> tuple[str, ...]:
    return _defer_pinned_retries(belief, _fallback_order(belief))


def _fallback_order(belief: BeliefState) -> tuple[str, ...]:
    actions = tuple(dict.fromkeys(move for move in belief.legal_actions if isinstance(move, str)))
    board = visible_board(belief.visible_fen)
    last = latest_move(belief)
    capture = last.capture_square if last and not last.ours else None
    checked = bool(last and not last.ours and last.checks)
    scores = [
        (uci, _fallback_score(belief, board=board, uci=uci, latest_capture=capture, checked=checked)) for uci in actions
    ]
    order = _distinct_routes([uci for uci, _ in sorted(scores, key=lambda item: (-item[1], item[0]))])
    return _feasible_first(belief, board, order) if board else order


def _defer_pinned_retries(belief: BeliefState, order: tuple[str, ...]) -> tuple[str, ...]:
    """After a refused jump or single step, keep only moves along the pin line."""
    last = latest_move(belief)
    if not last or last.ours or last.checks or len(order) < 2:
        return order
    board = visible_board(belief.visible_fen)
    if not board or (king := board.king(belief.color)) is None:
        return order

    pins = {}

    def note_refusal(move: chess.Move) -> None:
        # A knight jump or a one-square slider move has no hidden
        # intermediate blocker. An enemy on the target would be taken.
        # Outside check, only exposing our king can make it illegal.
        source = move.from_square
        if board.piece_type_at(source) not in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            return
        ray = chess.ray(king, source)
        if (
            ray
            and not ray & chess.BB_SQUARES[move.to_square]
            and not chess.between(king, source) & board.occupied
            and not chess.between(source, move.to_square)
            and board.is_pseudo_legal(move)
        ):
            pins[source] = ray

    for move in rejected_moves(belief):
        note_refusal(move)
    possible, deferred = [], []
    for uci in order:
        move = parse_move(uci)
        if move and move.from_square in pins and not pins[move.from_square] & chess.BB_SQUARES[move.to_square]:
            deferred.append(uci)
            continue
        possible.append(uci)
        # Reaching the next attempt means this one was refused.
        if move:
            note_refusal(move)
    return tuple(possible + deferred)


def _feasible_first(belief: BeliefState, board: chess.Board, order: Sequence[str]) -> tuple[str, ...]:
    """Keep impossible retries behind every possible reply, even after sample depletion."""
    last = latest_move(belief)
    checks = last.checks if last and not last.ours else ()
    capture = last.capture_square if last and not last.ours else None

    def blocked_push(move: chess.Move) -> bool:
        # The capturer occupies the announced square. After en passant
        # it occupies the square just behind it, still blocking the push.
        return (
            capture is not None
            and move.from_square % 8 == move.to_square % 8
            and board.piece_type_at(move.from_square) == chess.PAWN
            and (
                move.to_square == capture
                or bool(chess.between(move.from_square, move.to_square) & chess.BB_SQUARES[capture])
            )
        )

    king = board.king(belief.color)
    if checks and king is not None:

        def evasion(uci: str) -> bool:
            move = parse_move(uci)
            if not move or blocked_push(move):
                return False
            if move.from_square == king:
                return not board.is_castling(move)
            if len(checks) > 1 or checks == ("CHECK_DOUBLE",):
                return False
            if (
                check_direction(move.to_square, king) in checks
                and not chess.between(move.to_square, king) & board.occupied
            ):
                return True
            # En passant can take a checking pawn off the destination.
            victim = move.to_square + (-8 if belief.color else 8)
            return (
                board.piece_type_at(move.from_square) == chess.PAWN
                and chess.square_rank(move.to_square) == (5 if belief.color else 2)
                and move.from_square % 8 != move.to_square % 8
                and chess.BB_PAWN_ATTACKS[not belief.color][victim] & chess.BB_SQUARES[king] != 0
                and check_direction(victim, king) in checks
            )

        return tuple(sorted(order, key=evasion, reverse=True))

    # Outside check, a longer slider move along a rejected route cannot
    # succeed. In check only the farther destination might interpose.
    refused = {}
    for move in rejected_moves(belief):
        refused[move.from_square] = refused.get(move.from_square, 0) | chess.BB_SQUARES[move.to_square]
    possible, deferred = [], []
    for uci in order:
        move = parse_move(uci)
        if move and blocked_push(move):
            deferred.append(uci)
            continue
        if move and board.piece_type_at(move.from_square) in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            targets = refused.get(move.from_square, 0)
            if targets & chess.between(move.from_square, move.to_square):
                deferred.append(uci)
                continue
            refused[move.from_square] = targets | chess.BB_SQUARES[move.to_square]
        possible.append(uci)
    return tuple(possible + deferred)


def _pv_move(info: Mapping[str, Any]) -> chess.Move | None:
    pv = info.get("pv")
    if not isinstance(pv, list) or not pv:
        return None
    move = pv[0]
    return move if isinstance(move, chess.Move) else None


def _engine_score(info: Mapping[str, Any], *, color: chess.Color) -> float | None:
    score = info.get("score")
    if not isinstance(score, chess.engine.PovScore):
        return None
    value = score.pov(color).score(mate_score=_MATE_SCORE)
    return float(value) if value is not None else None


def _fallback_score(
    belief: BeliefState,
    *,
    board: chess.Board | None,
    uci: str,
    latest_capture: chess.Square | None,
    checked: bool,
) -> float:
    move = parse_move(uci)
    if move is None:
        return -10000.0
    score = 0.0
    piece = board.piece_at(move.from_square) if board is not None else None
    if piece is None or piece.color != belief.color:
        score -= 250.0
    else:
        score += _development_score(board=board, color=belief.color, move=move, piece=piece)
        if move.promotion:
            score += PIECE_VALUES.get(move.promotion, 0.0)
        if piece.piece_type == chess.PAWN and chess.square_file(move.from_square) != chess.square_file(move.to_square):
            # When the pool is depleted or the clock is short, spend a
            # Berkeley retry on a known recapture before any blind probes.
            if belief.ruleset == "berkeley" and latest_capture != move.to_square:
                score -= 60.0
            else:
                score += 90.0
        if latest_capture is not None and move.to_square == latest_capture:
            score += 260.0
        elif checked and piece.piece_type in (chess.QUEEN, chess.ROOK):
            # Try a king escape before risking a major on a checking line.
            score -= 100
    score += _centrality(move.to_square) * 4.0
    score += _move_distance(uci) * 2.0
    return score


def _development_score(*, board: chess.Board, color: chess.Color, move: chess.Move, piece: chess.Piece) -> float:
    if piece.piece_type == chess.PAWN:
        direction = 1 if color == chess.WHITE else -1
        rank_gain = (chess.square_rank(move.to_square) - chess.square_rank(move.from_square)) * direction
        return (rank_gain * 12.0) + _centrality(move.to_square)
    if piece.piece_type in {chess.KNIGHT, chess.BISHOP} and _is_home_minor(color=color, square=move.from_square):
        return 28.0 + _centrality(move.to_square)
    if piece.piece_type == chess.ROOK and _file_has_no_own_pawns(
        board=board, color=color, file=chess.square_file(move.to_square)
    ):
        return 16.0
    return _centrality(move.to_square) - _centrality(move.from_square)


def _is_home_minor(*, color: chess.Color, square: chess.Square) -> bool:
    home_rank = 0 if color == chess.WHITE else 7
    return chess.square_rank(square) == home_rank and chess.square_file(square) in {1, 2, 5, 6}


def _file_has_no_own_pawns(*, board: chess.Board, color: chess.Color, file: int) -> bool:
    for rank in range(8):
        if board.piece_at(chess.square(file, rank)) == chess.Piece(chess.PAWN, color):
            return False
    return True


def _centrality(square: chess.Square) -> float:
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    return 7.0 - (abs(file - 3.5) + abs(rank - 3.5))


def _move_distance(uci: str) -> int:
    if len(uci) < 4:
        return -1
    try:
        start = chess.parse_square(uci[:2])
        end = chess.parse_square(uci[2:4])
    except ValueError:
        return -1
    return max(
        abs(chess.square_file(end) - chess.square_file(start)), abs(chess.square_rank(end) - chess.square_rank(start))
    )


def _open_engine(path: str) -> chess.engine.SimpleEngine:
    return chess.engine.SimpleEngine.popen_uci(path)


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _int_env(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return min(maximum, max(minimum, parsed))


def _optional_int_env(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _float_env(
    name: str,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    raw = os.environ.get(name, str(default)).strip()
    try:
        parsed = float(raw)
    except ValueError:
        return default
    if minimum is not None:
        parsed = max(minimum, parsed)
    if maximum is not None:
        parsed = min(maximum, parsed)
    return parsed
