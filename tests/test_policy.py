import random
import shutil

import chess
import chess.engine
import pytest

from stockfish_bot.belief import BeliefState
from stockfish_bot.policy import (
    StockfishConfig,
    fallback_ranked_actions,
    ranked_actions,
    sample_hypothesis_boards,
)

VISIBLE_WHITE_OPENING = "8/8/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"


def belief_with_only_opponent_king() -> BeliefState:
    return BeliefState.from_api_state(
        {
            "game_id": "game-1",
            "state": "active",
            "turn": "white",
            "your_color": "white",
            "your_fen": VISIBLE_WHITE_OPENING,
            "allowed_moves": ["e2e4", "d2d4"],
            "possible_actions": ["move"],
            "move_number": 1,
            "material_summary": {
                "white": {"pieces_remaining": 16, "pawns_captured": 0},
                "black": {"pieces_remaining": 1, "pawns_captured": 8},
            },
            "referee_log": [],
        },
        ruleset="wild16",
    )


class FakeEngine:
    def __init__(self, scores: dict[str, int]) -> None:
        self.scores = scores
        self.closed = False

    def analyse(self, board, limit, *, root_moves, multipv):
        infos = []
        for move in sorted(root_moves, key=lambda item: self.scores.get(item.uci(), 0), reverse=True)[:multipv]:
            infos.append(
                {
                    "pv": [move],
                    "score": chess.engine.PovScore(chess.engine.Cp(self.scores.get(move.uci(), 0)), chess.WHITE),
                }
            )
        return infos

    def quit(self) -> None:
        self.closed = True


def test_sample_hypothesis_boards_places_public_opponent_material() -> None:
    belief = belief_with_only_opponent_king()

    boards = sample_hypothesis_boards(belief, count=2, rng=random.Random(7))

    assert len(boards) == 2
    for board in boards:
        pieces = board.piece_map()
        assert sum(1 for piece in pieces.values() if piece.color == chess.BLACK) == 1
        assert board.king(chess.WHITE) == chess.E1
        assert board.king(chess.BLACK) is not None
        assert board.piece_at(chess.E2) == chess.Piece(chess.PAWN, chess.WHITE)


def test_ranked_actions_uses_stockfish_root_scores() -> None:
    belief = BeliefState.from_api_state(
        {"your_color": "white", "your_fen": VISIBLE_WHITE_OPENING, "allowed_moves": ["e2e4", "d2d4"]}
    )
    fake = FakeEngine({"e2e4": 120, "d2d4": 20})
    config = StockfishConfig(sample_count=1, multipv=2, random_seed=3, depth=1, time_limit_seconds=0.0)

    ranked = ranked_actions(belief, config=config, engine_factory=lambda _path: fake)

    assert ranked[0] == "e2e4"
    assert fake.closed is True


def test_ranked_actions_falls_back_when_engine_missing() -> None:
    belief = BeliefState.from_api_state(
        {
            "game_id": "game-1",
            "state": "active",
            "turn": "white",
            "your_color": "white",
            "your_fen": "8/P7/8/8/8/8/8/4K3 w - - 0 1",
            "allowed_moves": ["a7a8n", "a7a8q"],
            "possible_actions": ["move"],
            "move_number": 1,
            "material_summary": {
                "white": {"pieces_remaining": 2, "pawns_captured": 7},
                "black": {"pieces_remaining": 1, "pawns_captured": 8},
            },
            "referee_log": [],
        },
        ruleset="wild16",
    )
    config = StockfishConfig(sample_count=1, random_seed=1)

    ranked = ranked_actions(
        belief, config=config, engine_factory=lambda _path: (_ for _ in ()).throw(FileNotFoundError())
    )

    assert ranked == fallback_ranked_actions(belief)
    assert ranked[0] == "a7a8q"


def test_rejection_plan_conditions_second_attempt_on_the_first_failing():
    from stockfish_bot.policy import _attempt_plan

    actions = ("e4d5", "g1f3", "e4f5")
    # Nf3 looks sound in the first world. If exd5 failed, only the second
    # world would remain and Nf3 there hangs a knight.
    rows = [
        {"e4d5": (230, 0), "g1f3": (0, 0)},
        {"e4f5": (120, 0), "g1f3": (-280, -300)},
    ]
    assert _attempt_plan(actions, rows, {}, retry=65) == ("e4d5", "e4f5", "g1f3")


def test_partial_multipv_in_lost_world_cannot_prefer_illegality():
    from stockfish_bot.policy import _attempt_plan, _relative_scores, _sample_scores

    board = chess.Board()
    engine = FakeEngine({"e2e4": -1200, "d2d4": -1300})
    moves = [chess.Move.from_uci(uci) for uci in engine.scores]
    lines = _sample_scores(
        board=board,
        root_moves=moves,
        engine=engine,
        limit=chess.engine.Limit(depth=1),
        multipv=1,
    )
    scores = _relative_scores(lines, moves, 50)
    assert scores == {moves[0]: 0.0, moves[1]: -50.0}
    rows = [{m.uci(): (0, value) for m, value in scores.items()}]
    order = _attempt_plan(["a2b3", "d2d4", "e2e4"], rows, {}, retry=65)
    assert order == ("e2e4", "a2b3", "d2d4")


def test_engine_only_sees_supported_roots_and_no_referee_board():
    class InspectEngine(FakeEngine):
        calls = 0

        def analyse(self, board, limit, *, root_moves, multipv):
            self.calls += 1
            assert board.fen() == chess.STARTING_FEN
            assert {m.uci() for m in root_moves} == {"d2d4", "e2e4"}
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    belief = BeliefState.from_api_state(
        {
            "your_color": "white",
            "your_fen": VISIBLE_WHITE_OPENING,
            "allowed_moves": ["d2d4", "d2d4", "e2e4"],
            "full_fen": "should never be read",
            "referee_log": [{"replay_fen": {"full": "irrelevant"}}],
        }
    )
    engine = InspectEngine({"d2d4": 20, "e2e4": 100})
    assert ranked_actions(belief, engine_factory=lambda _: engine) == ("e2e4", "d2d4")
    assert engine.calls == 1 and engine.closed


def test_low_clock_skips_engine_start_and_uses_distinct_routes():
    belief = BeliefState.from_api_state(
        {
            "your_color": "white",
            "your_fen": "8/P7/8/8/8/8/8/4K3 w - - 0 1",
            "allowed_moves": ["a7a8q", "a7a8n", "a7a8r", "e1e2"],
            "clock": {"opening_remaining": 1.9, "white_remaining": 300, "black_remaining": 1},
        }
    )

    def forbidden(_):
        raise AssertionError("short opening clock must bypass the UCI process")

    assert belief.seconds_left == 1.9
    assert ranked_actions(belief, engine_factory=forbidden) == ("a7a8q", "e1e2", "a7a8r", "a7a8n")


def test_capturing_a_known_piece_prefers_a_pawn_to_a_queen():
    from stockfish_bot.belief import restore_belief_snapshot

    state = {
        "your_color": "white",
        "your_fen": "8/8/8/8/8/6Q1/1P6/2K5 w - - 0 1",
        "allowed_moves": ["b2c3", "g3c3", "c1d1"],
        "material_summary": {"black": {"pieces_remaining": 3, "pawns_captured": 8}},
        "referee_turns": [
            {"black": [{"kind": "capture", "messages": ["Piece captured at C3"]}]},
            {"white": [{"kind": "status", "message": "1 pawn try"}]},
        ],
    }
    belief = restore_belief_snapshot(BeliefState.from_api_state(state), None)
    assert belief.positions
    engine = FakeEngine({"b2c3": 0, "g3c3": 100})
    assert ranked_actions(belief, engine_factory=lambda _: engine)[0] == "b2c3"


def test_fallback_uses_current_capture_only_and_recognizes_check_evasions():
    from dataclasses import replace

    from stockfish_bot.evidence import Event

    belief = BeliefState.from_api_state(
        {
            "your_color": "white",
            "your_fen": "8/8/8/8/8/8/P7/1N2K3 w - - 0 1",
            "allowed_moves": ["b1a3", "a2a4", "e1f1"],
            "referee_log": [{"ply": 2, "announcement": "Opponent move — Pawn captured at A3"}],
        }
    )
    assert fallback_ranked_actions(belief)[0] == "b1a3"
    checked = replace(belief, events=(*belief.events, Event(True, "d2d3"), Event(False, checks=("CHECK_FILE",))))
    assert fallback_ranked_actions(checked)[0] == "e1f1"


# Two independent placements confirm Qg7#. Qf5 stays legal throughout.
_MATE_A = "7k/ppp2Q2/7B/8/8/1K6/8/8 w - - 0 1"
_MATE_B = "7k/1pp2Q2/p6B/8/8/1K6/8/8 w - - 0 1"
_NO_MATE = "3k4/ppp2Q2/7B/8/8/1K6/8/8 w - - 0 1"


@pytest.mark.parametrize(
    "positions, require_all, expected",
    [
        ((_MATE_A,), False, 0),
        ((_MATE_A, _MATE_A.replace("0 1", "2 2")), False, 0),
        ((_MATE_A, _MATE_B), True, 2),
        ((_MATE_A, _MATE_B, _NO_MATE), False, 2),
        ((_MATE_A, _MATE_B, _NO_MATE), True, 0),
        ((_MATE_A, _MATE_B, _NO_MATE, _NO_MATE.replace("ppp2Q2", "1pp2Q2")), False, 2),
        ((_MATE_A, _MATE_B, "8/5Q2/7B/8/8/1K6/8/1k6 w - - 0 1"), False, 0),  # Stalemate.
        ((_MATE_A, _MATE_B, "7k/pp3Q2/7B/8/3n4/1K6/8/8 w - - 0 1"), False, 0),  # In check.
    ],
)
def test_mate_support_checks_legality_stalemate_and_distinct_positions(positions, require_all, expected):
    from stockfish_bot.policy import _mate_support

    assert all(chess.Board(fen).is_valid() for fen in positions)
    assert _mate_support(chess.Move.from_uci("f7g7"), positions, require_all=require_all) == expected


@pytest.mark.parametrize(
    "rule, clock, distance, pawn_call, first",
    [
        ("berkeley", 1200, 1, False, "f7g7"),
        ("berkeley", 1200, 2, False, "f7f5"),
        ("berkeley", 5, 1, False, "f7f5"),
        ("wild16", 1200, 1, True, "e3d4"),
        ("cincinnati", 1200, 1, True, "e3d4"),
        ("cincinnati", 1200, 1, False, "f7g7"),
    ],
)
def test_mate_credit_uses_existing_uci_lines_and_respects_pawn_calls(rule, clock, distance, pawn_call, first):
    from stockfish_bot.evidence import Event

    class MateEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            assert all(board.is_legal(m) for m in root_moves)
            calls.append(limit.time)
            lines = super().analyse(board, limit, root_moves=root_moves, multipv=multipv)
            if board.king(chess.BLACK) == chess.H8:
                for line in lines:
                    if line["pv"][0].uci() == "f7g7":
                        line["score"] = chess.engine.PovScore(chess.engine.Mate(distance), chess.WHITE)
            return lines

    calls = []
    last = Event(
        False,
        pawn_tries=1 if rule == "wild16" else None,
        has_pawn_capture=pawn_call if rule == "cincinnati" else None,
    )
    visible = "8/5Q2/7B/8/8/1K6/8/8 w - - 0 1"
    positions = (_MATE_A, _MATE_B, _NO_MATE)
    if pawn_call:
        visible = visible.replace("1K6", "1K2P3")
        positions = tuple(fen.replace("/8/1K6/", "/3p4/1K2P3/") for fen in positions)
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen=visible,
        legal_actions=("f7g7", "e3d4" if pawn_call else "f7f5"),
        positions=positions,
        events=(last,),
        seconds_left=clock,
        ruleset=rule,
    )
    order = ranked_actions(belief, config=StockfishConfig(random_seed=2), engine_factory=lambda _: MateEngine({}))
    assert order[0] == first
    assert set(order) == set(belief.legal_actions)
    assert calls == [0.05] * (2 if clock == 5 else 3)


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_uci_mate_outweighs_the_kings_illegal_recapture(color):
    from stockfish_bot.policy import Weights, _tactics

    boards = [chess.Board(fen) for fen in (_MATE_A, _MATE_B)]
    visible = chess.Board("8/5Q2/7B/8/8/1K6/8/8 w - - 0 1")
    if color == chess.BLACK:
        boards = [b.mirror() for b in boards]
        visible = visible.mirror()
    mate, quiet = ("f7g7", "f7f5") if color else ("f2g2", "f2f4")
    for board in boards:
        move = chess.Move.from_uci(mate)
        assert _tactics(board, move, Weights()) < 0
        board.push(move)
        assert board.is_checkmate()
        board.pop()
    belief = BeliefState(
        color=color,
        visible_fen=visible.fen(),
        legal_actions=(quiet, mate),
        positions=tuple(b.fen() for b in boards),
        ruleset="berkeley",
    )
    config = StockfishConfig(stockfish_path="stockfish", time_limit_seconds=0, depth=4)
    assert ranked_actions(belief, config=config) == (mate, quiet)


@pytest.fixture
def mate_retry():
    # Qf5 is blocked on precisely the two boards where Qg7 mates.
    return BeliefState(
        color=chess.WHITE,
        visible_fen="8/5Q2/7B/8/8/1K6/8/8 w - - 0 1",
        legal_actions=("f7g7", "f7f5", "f7g8", "f7h7"),
        positions=(
            "7k/1pp2Q2/5p1B/8/8/1K6/8/8 w - - 0 1",
            "7k/pp3Q2/5p1B/8/8/1K6/8/8 w - - 0 1",
            _NO_MATE,
            "3k4/1pp2Q2/p6B/8/8/1K6/8/8 w - - 0 1",
            "3k4/1pp2Q2/7B/p7/8/1K6/8/8 w - - 0 1",
        ),
        ruleset="wild16",
    )


@pytest.mark.parametrize(
    "comparison, first, extra",
    [
        ("small", "f7g7", 2),
        ("initial", "f7f5", 0),
        ("large", "f7f5", 2),
        ("missing", "f7f5", 1),
        ("faster", "f7f5", 1),
    ],
)
def test_mate_retry_compares_every_displaced_attempt(mate_retry, comparison, first, extra):
    calls = []

    class RetryEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            assert all(board.is_legal(m) for m in root_moves)
            assert multipv == 2
            calls.append(limit.time)
            if comparison == "initial":
                self.scores["f7f5"] = 400
            if len(root_moves) == 2:
                assert [m.uci() for m in root_moves] == ["f7f5", "f7g7"]
                assert board.king(chess.BLACK) == chess.D8
                if comparison == "missing":
                    multipv = 1
                if comparison == "large" and len(calls) == 6:
                    self.scores["f7f5"] = 400
            lines = super().analyse(board, limit, root_moves=root_moves, multipv=multipv)
            if board.king(chess.BLACK) == chess.H8:
                assert lines[0]["pv"][0].uci() == "f7g7"
                lines[0]["score"] = chess.engine.PovScore(chess.engine.Mate(1), chess.WHITE)
            elif comparison == "faster" and len(root_moves) == 2:
                for distance, line in enumerate(lines, 1):
                    line["score"] = chess.engine.PovScore(chess.engine.Mate(distance), chess.WHITE)
            return lines

    engine = RetryEngine({"f7f5": 399, "f7g7": 0, "f7h7": -500, "f7g8": -500})
    config = StockfishConfig(multipv=2, random_seed=1)
    order = ranked_actions(mate_retry, config=config, engine_factory=lambda _: engine)
    assert order[0] == first
    assert set(order) == set(mate_retry.legal_actions)
    assert calls == pytest.approx([0.035] * 4 + [0.015] * extra)


@pytest.mark.parametrize("spare, prior", [(1, 2), (3, 0), (3, 3)])
def test_skip_mate_retry_without_coverage_or_time(spare, prior):
    from stockfish_bot.policy import _review_mate_retry

    board = chess.Board()
    candidate = chess.Move.from_uci("e2e4")
    reviews = [(i, board, {}) for i in range(3)]
    outcomes = [{"e2e4": (0, 0)} for _ in reviews]
    for row in outcomes[:prior]:
        row["d2d4"] = (0, 0)
    # No UCI process should be needed if a comparison cannot cover all
    # differences or every board would already accept the same attempt.
    assert _review_mate_retry(
        None, chess.engine.Limit(depth=2), reviews, ("d2d4", "e2e4"), outcomes, {"e2e4": candidate}, spare
    ) == (None, 0)


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
def test_uci_compares_the_mating_retry(mate_retry):
    config = StockfishConfig(stockfish_path="stockfish", time_limit_seconds=0, depth=4, multipv=2, random_seed=1)
    assert ranked_actions(mate_retry, config=config)[0] == "f7g7"


# Qa8 mates if a rook blocks b6. With an unseen bishop on e4 it
# loses the queen. Qb5 is guarded by a4 and fails on both mate boards.
_CHECK_ROUTES = (
    "1Q6/5p1p/kr6/8/P7/8/7K/8 w - - 0 1",
    "1Q6/7p/kr3p2/8/P7/8/7K/8 w - - 0 1",
    "1Q6/5p1p/k7/8/P3b3/8/7K/8 w - - 0 1",
    "1Q6/7p/k4p2/8/P3b3/8/7K/8 w - - 0 1",
    "1Q6/5p2/k6p/8/P3b3/8/7K/8 w - - 0 1",
)


@pytest.mark.parametrize(
    "clock,comparison,first,extra",
    [
        (10, "both", "b8b5", 2),
        (10, "missing", "b8a8", 1),
        (10, "split", "b8a8", 2),
        (10, "losing", "b8a8", 1),
        (5, "both", "b8a8", 0),
    ],
)
def test_review_a_guarded_check_in_two_remaining_slots(clock, comparison, first, extra):
    calls = []

    class CheckEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append(limit.time)
            assert multipv == 2 and all(board.is_legal(m) for m in root_moves)
            if len(root_moves) == 2:
                assert [m.uci() for m in root_moves] == ["b8a8", "b8b5"]
                assert board.bishops
                self.scores = {"b8b5": 500, "b8a8": -500}
                if comparison == "missing":
                    multipv = 1
                if comparison == "split" and len(calls) == 6:
                    self.scores["b8a8"] = 600
            lines = super().analyse(board, limit, root_moves=root_moves, multipv=multipv)
            if len(root_moves) == 2 and comparison == "losing":
                for n, line in enumerate(lines):
                    line["score"] = chess.engine.PovScore(chess.engine.Mate(n - 3), chess.WHITE)
            if board.rooks:
                assert lines[0]["pv"][0].uci() == "b8a8"
                lines[0]["score"] = chess.engine.PovScore(chess.engine.Mate(1), chess.WHITE)
            return lines

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="1Q6/8/8/8/P7/8/7K/8 w - - 0 1",
        legal_actions=("b8a8", "b8b5", "h2g2", "h2g1", "h2g3"),
        ruleset="berkeley",
        positions=_CHECK_ROUTES,
        seconds_left=clock,
    )
    engine = CheckEngine({"b8a8": 300, "b8b5": 1, "h2g2": 0, "h2g3": -40, "h2g1": -45})
    config = StockfishConfig(multipv=2, random_seed=1)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: engine)
    assert set(order) == set(belief.legal_actions)
    assert order[0] == first
    if first == "b8b5":
        assert order[1] == "b8a8"
    assert calls == pytest.approx(([0.035] * 4 if clock >= 10 else [0.05] * 2) + [0.015] * extra)


@pytest.mark.parametrize("case", ["mate", "tie", "duplicate", "unreported", "unguarded", "refused"])
def test_skip_guarded_check_without_coverage_or_if_it_displaces_a_mate(case):
    from stockfish_bot.policy import _guarded_check

    boards = list(map(chess.Board, _CHECK_ROUTES))
    attack, check = map(chess.Move.from_uci, ("b8a8", "b8b5"))
    plan = ("b8a8", "b8b5")
    if case == "mate":
        # A knight now guards b6, so Qa8 can mate even with the file open.
        for board in boards:
            board.set_piece_at(chess.D7, chess.Piece(chess.KNIGHT, chess.WHITE))
        boards[0].remove_piece_at(chess.B6)
        boards[0].set_piece_at(chess.E6, chess.Piece(chess.ROOK, chess.BLACK))
        assert boards[0].is_legal(check)
        boards[0].push(attack)
        assert boards[0].is_checkmate()
        boards[0].pop()
    elif case == "tie":
        boards.pop()
    elif case == "duplicate":
        boards[3:] = [boards[2]] * 2
    elif case == "unguarded":
        for board in boards:
            board.remove_piece_at(chess.A4)
    elif case == "refused":
        # The earlier slide rules out all three bishop placements.
        plan = ("b8b4",) + plan
    lines = {attack: -100} if case == "unreported" else {attack: -100, check: 100}
    assert _guarded_check(
        None, chess.engine.Limit(depth=1), [q.fen() for q in boards], [(0, boards[2], lines)], plan, {"b8a8": attack}
    ) is None


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("white", [True, False])
def test_stockfish_preserves_a_mating_retry_after_a_guarded_check(white):
    from stockfish_bot.policy import _guarded_check

    boards = list(map(chess.Board, _CHECK_ROUTES))
    if not white:
        boards = [board.mirror() for board in boards]
    prefix, mate, check = ("a4b5", "b8a8", "b8b5") if white else ("a5b4", "b1a1", "b1b4")
    attack = chess.Move.from_uci(mate)
    reviews = [(0, boards[2], {attack: -100, chess.Move.from_uci(check): 100})]
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        result = _guarded_check(
            engine,
            chess.engine.Limit(depth=6),
            [q.fen() for q in boards],
            reviews,
            (prefix, mate, check),
            {mate: attack},
        )
    assert result == (prefix, check, mate)
    for board in boards:
        move = next(chess.Move.from_uci(u) for u in result if board.is_legal(chess.Move.from_uci(u)))
        blocked = bool(board.rooks)
        board.push(move)
        assert board.is_checkmate() == blocked
        assert not list(board.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]))


_BLOCKED_PROMOTION = "R7/P7/2p2pk1/8/8/8/8/7K w - - 0 1"


@pytest.mark.parametrize("white", [True, False])
def test_promotion_blockers_are_friendly_non_kings(white):
    from stockfish_bot.policy import _promotion_blockers

    # Only the rook on a8 blocks our pawn. The king on c8 must not be
    # encouraged to step aside, nor does the opposing h-pawn count.
    board = chess.Board("R1K4R/P1P4p/8/8/6k1/8/8/8 w - - 0 1")
    if not white:
        board = board.mirror()
    assert board.is_valid()
    assert _promotion_blockers(board, white) == (chess.BB_A8 if white else chess.BB_A1)


@pytest.mark.parametrize(
    "fen, move, reply, safe",
    [
        (_BLOCKED_PROMOTION, "a8d8", "g6f5", True),
        (_BLOCKED_PROMOTION, "a8d8", "g6e4", False),  # Illegal reply.
        ("R7/P7/2n3k1/8/8/8/8/7K w - - 0 1", "a8d8", "c6d8", False),  # Blocker taken.
        ("R7/P7/1b4k1/8/8/8/8/7K w - - 0 1", "a8d8", "b6a7", False),  # Pawn taken.
        ("R7/P7/1n4k1/8/8/8/8/7K w - - 0 1", "a8d8", "g6f5", False),  # Knight takes queen.
        ("R7/P7/2k1K3/8/8/8/8/8 w - - 0 1", "a8b8", "c6c7", False),  # Stalemate.
    ],
)
def test_opening_a_promotion_tests_the_actual_continuation(fen, move, reply, safe):
    from stockfish_bot.policy import _opens_promotion

    board = chess.Board(fen)
    root = chess.Move.from_uci(move)
    assert board.is_valid() and board.is_legal(root)
    assert _opens_promotion(board, root, chess.Move.from_uci(reply)) is safe
    assert board.fen() == fen and not board.move_stack


@pytest.mark.parametrize(
    "seconds, gap, continuation, first",
    [
        (60, 5, "legal", "a8d8"),
        (60, 5, "missing", "h1g1"),
        (60, 5, "invalid", "h1g1"),
        (60, 30, "legal", "h1g1"),
        (5, 5, "legal", "h1g1"),
    ],
)
def test_promotion_clearance_uses_the_initial_engine_response(seconds, gap, continuation, first):
    calls = []

    class ReplyEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append(limit.time)
            lines = super().analyse(board, limit, root_moves=root_moves, multipv=multipv)
            if continuation != "missing":
                for line in lines:
                    line["pv"].append(chess.Move.from_uci("g6f5") if continuation == "legal" else None)
            return lines

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="R7/P7/8/8/8/8/8/7K w - - 0 1",
        positions=(_BLOCKED_PROMOTION,),
        legal_actions=("a8d8", "h1g1"),
        seconds_left=seconds,
        ruleset="cincinnati",
    )
    engine = ReplyEngine({"h1g1": gap, "a8d8": 0})
    order = ranked_actions(belief, engine_factory=lambda _: engine)
    assert order[0] == first
    assert set(order) == set(belief.legal_actions)
    assert calls == [0.05]


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("white", [True, False])
def test_uci_supplies_a_reply_after_the_rook_clears_the_square(white):
    from stockfish_bot.policy import _opens_promotion, _sample_scores

    board = chess.Board(_BLOCKED_PROMOTION)
    if not white:
        board = board.mirror()
    moves = [chess.Move.from_uci(u) for u in (("a8d8", "a8e8") if white else ("a1d1", "a1e1"))]
    replies = {}
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        scores = _sample_scores(
            board=board,
            root_moves=moves,
            engine=engine,
            limit=chess.engine.Limit(depth=6),
            multipv=2,
            replies=replies,
        )
    assert set(scores) == set(moves)
    assert replies and all(_opens_promotion(board, move, reply) for move, reply in replies.items())


def test_mate_threat_outside_engine_sample_beats_a_speculative_pawn_capture():
    from stockfish_bot.policy import _mate_threats

    board = chess.Board()
    for uci in ("g1f3", "d7d5", "e2e3", "e7e5", "f3e5", "d5d4", "d1f3"):
        board.push_uci(uci)
    moves = {chess.Move.from_uci(uci): uci for uci in ("d4e3", "d8e7")}
    # The queen defense prevents Qxf7# in the threatened world.
    assert _mate_threats([chess.STARTING_FEN, board.fen()], moves) == {"d4e3": 800}


def test_refuted_pool_defers_material_danger_but_preserves_the_public_fallback():
    from stockfish_bot.policy import _attempt_plan

    # Refusal of e2e4 invalidates the only world. Avoid the exposed
    # queen grab but keep a2b3 ahead of the former engine choice d2d4.
    rows = [{"e2e4": (0, 0), "d1g4": (-500, -5), "d2d4": (0, -50)}]
    order = _attempt_plan(["d1g4", "a2b3", "d2d4", "e2e4"], rows, {}, retry=65)
    assert order == ("e2e4", "a2b3", "d2d4", "d1g4")


def test_blind_probe_values_support_after_an_earlier_refusal():
    from stockfish_bot.policy import _attempt_plan

    # A pawn grab in only one of eight worlds cannot justify seven
    # refusals. If a different probe rules out the other seven, it can.
    rows = [{"g1f3": (0, 0), "d4c5": (250, 0)}] * 7 + [{"g1f3": (0, 0), "e4f5": (350, 0)}]
    assert _attempt_plan(("g1f3", "e4f5"), rows, {}, 65, probes={"e4f5"})[0] == "g1f3"
    assert _attempt_plan(("g1f3", "e4f5", "d4c5"), rows, {}, 65, probes={"e4f5", "d4c5"}) == ("d4c5", "e4f5", "g1f3")
    assert _attempt_plan(("g1f3", "e4f5"), rows, {}, 65)[0] == "e4f5"


def test_promotion_bonus_cannot_override_a_rank_check():
    from stockfish_bot.evidence import Event

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/5P2/8/8/Q7/8/3K4/8 w - - 0 1",
        positions=("7k/5P2/8/8/Q7/8/3K2r1/8 w - - 0 1",),
        legal_actions=("f7f8q", "a4a5", "d2c3"),
        ruleset="berkeley",
        events=(Event(False, checks=("CHECK_RANK",)),),
    )
    assert ranked_actions(belief, engine_factory=lambda _: FakeEngine({}))[0] == "d2c3"


def test_slider_refusal_rules_out_longer_routes_except_for_check_evasions():
    from dataclasses import replace

    from stockfish_bot.evidence import Event
    from stockfish_bot.policy import _feasible_first

    order = ("a3b3", "a3d3", "d1e1", "a3a4")
    board = chess.Board("8/8/8/8/8/R7/8/3K4 w - - 0 1")
    belief = BeliefState(chess.WHITE, board.fen(), order)
    assert _feasible_first(belief, board, order) == ("a3b3", "d1e1", "a3a4", "a3d3")
    retry = Event(True, "a3b3", move_done=False)
    restored = replace(belief, events=(retry,), legal_actions=order[1:])
    assert _feasible_first(restored, board, order[1:]) == ("d1e1", "a3a4", "a3d3")
    checked = replace(restored, events=(Event(False, checks=("CHECK_FILE",)), retry))
    assert _feasible_first(checked, board, order[1:]) == order[1:]


def test_diagonal_check_by_a_pawn_can_be_answered_en_passant():
    from stockfish_bot.evidence import Event
    from stockfish_bot.policy import _feasible_first

    board = chess.Board("8/8/8/4P3/4K3/8/8/8 w - - 0 1")
    order = ("e5e6", "e5d6", "e4f4")
    belief = BeliefState(chess.WHITE, board.fen(), order, events=(Event(False, checks=("CHECK_LONG_DIAGONAL",)),))
    assert _feasible_first(belief, board, order) == ("e5d6", "e4f4", "e5e6")


def test_rare_quiet_promotion_reaches_stockfish_within_short_clock_budget():
    from stockfish_bot.evidence import Event

    promoted = "5Q1r/1k6/8/8/8/8/8/K7 b - - 0 1"
    quiet = "7r/1k6/5P2/8/8/8/8/K7 b - - 0 1"
    belief = BeliefState(
        color=chess.BLACK,
        visible_fen="7r/1k6/8/8/8/8/8/8 b - - 0 1",
        positions=(quiet,) * 63 + (promoted,),
        legal_actions=("h8f8", "h8h4"),
        ruleset="berkeley",
        seconds_left=5,
        events=(
            Event(False, capture_square=chess.F6),
            Event(True, "h8h7"),
            Event(False),
            Event(True, "h7h8"),
            Event(False),
        ),
    )
    calls = []

    class RecordingEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append((board.fen(), limit.time))
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    config = StockfishConfig(sample_count=4, time_limit_seconds=1, random_seed=13)
    engine = RecordingEngine({})
    assert ranked_actions(belief, config=config, engine_factory=lambda _: engine) == ("h8f8", "h8h4")
    assert calls == [(promoted, 0.125), (quiet, 0.125)]


@pytest.mark.parametrize(
    "clock,complete,first,seconds",
    [
        (100, True, "a1a2", [0.035, 0.015]),
        (100, False, "f3e5", [0.035, 0.015]),
        (7, True, "f3e5", [0.05]),
    ],
)
def test_review_uses_the_same_budget_and_requires_both_scores(clock, complete, first, seconds):
    # MultiPV initially omits Nxe5. Taking the pawn more than offsets
    # the estimated 55 cp gap, but a direct comparison loses 500 cp.
    calls = []

    class PairEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append((limit.time, {move.uci() for move in root_moves}))
            assert multipv == 2
            if len(calls) == 2:
                self.scores = {"a1a2": 700, "f3e5": 200}
                if not complete:
                    multipv = 1
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    engine = PairEngine({"a1a2": 30, "a1b1": 25, "f3e5": 0})
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/5N2/8/R5K1 w - - 0 1",
        positions=("6k1/8/8/4p3/8/5N2/8/R5K1 w - - 0 1",),
        legal_actions=("a1a2", "a1b1", "f3e5"),
        seconds_left=clock,
    )
    order = ranked_actions(belief, config=StockfishConfig(multipv=2), engine_factory=lambda _: engine)
    assert order[0] == first
    assert set(order) == set(belief.legal_actions)
    assert [s for s, _ in calls] == pytest.approx(seconds)
    assert calls[0][1] == set(order)
    if len(calls) == 2:
        assert calls[1][1] == {"a1a2", "f3e5"}


def test_review_uses_first_supported_retry_and_caps_a_mating_loss():
    from stockfish_bot.policy import _review_plan

    board = chess.Board()
    anchor = chess.Move.from_uci("d2d4")
    outcomes = [{"e2e4": (100, -55), "d2d4": (0, 0)}]
    engine = FakeEngine({"d2d4": 20, "e2e4": -10000})
    # The first attempt fails on this board. Only d4 and e4 are relevant.
    assert _review_plan(
        engine,
        chess.engine.Limit(depth=1),
        [(0, board, {anchor: 20})],
        ("a2b3", "e2e4", "d2d4"),
        outcomes,
    ) == (True, 0)
    assert outcomes == [{"e2e4": (100, -450), "d2d4": (0, 0)}]


# Both pieces can take a rook on d4 in one position. In the other,
# the landing is empty and a pawn can take either piece.
_ROOK_ON_D4 = "5rk1/8/8/7p/3r4/8/1Q6/3R2K1 w - - 0 1"
_PAWN_COVERS_D4 = "r4rk1/8/8/2p5/8/8/1Q6/3R2K1 w - - 0 1"


@pytest.mark.parametrize("clock, first, budget", [(10, "g1h1", [35, 35, 15]), (5, "d1d4", [50, 50])])
def test_rook_review_does_not_send_a_queen_to_the_same_defended_square(clock, first, budget):
    calls = []

    class ProbeEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append(limit.time * 1000)
            if len(calls) > 2:
                assert {m.uci() for m in root_moves} == {"d1d3", "d1d4", "b2d4"}
                self.scores = {"d1d3": 300, "d1d4": -150, "b2d4": -400}
            elif board.piece_at(chess.D4):
                self.scores = {"d1d4": 300, "b2d4": 290, "d1d3": -40, "g1h1": -100, "b2c3": -100}
            else:
                self.scores = {"d1d3": 300, "g1h1": 280, "b2c3": 270}
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/1Q6/3R2K1 w - - 0 1",
        positions=(_ROOK_ON_D4, _PAWN_COVERS_D4),
        legal_actions=("d1d3", "g1h1", "b2c3", "d1d4", "b2d4"),
        seconds_left=clock,
        ruleset="cincinnati",
    )
    config = StockfishConfig(multipv=3, sample_count=2, random_seed=2)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: ProbeEngine({}))
    assert order[0] == first
    assert set(order) == set(belief.legal_actions)
    assert calls == pytest.approx(budget)


@pytest.mark.parametrize(
    "case,expected",
    [
        ("both", (-300, -450)),
        ("incomplete", (-300, -80)),
        ("missing_anchor", (-80, -80)),
        ("already_scored", (-300, -80)),
        ("no_capture", (-300, -80)),
        ("no_threat", (-300, -80)),
        ("two_lines", (-300, -80)),
        ("better_estimate", (-300, -80)),
    ],
)
def test_review_of_a_rook_probe_can_also_price_a_queen_on_the_same_square(case, expected):
    from stockfish_bot.policy import _review_plan

    empty = chess.Board(_PAWN_COVERS_D4)
    if case == "no_threat":
        empty.remove_piece_at(chess.C5)
    anchor, rook, queen = map(chess.Move.from_uci, ("d1d5", "d1d4", "b2d4"))
    lines = {anchor: 10}
    if case == "already_scored":
        lines[queen] = -70
    other = empty if case == "no_capture" else chess.Board(_ROOK_ON_D4)
    reviews = [(0, empty, lines), (1, other, {rook: 200, queen: 190})]
    outcomes = [{"d1d4": (20, -80), "b2d4": (30, -80)}, {"d1d4": (10, 0), "b2d4": (10, -10)}]
    calls = []

    class ReviewEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            assert board == empty and all(board.is_legal(m) for m in root_moves)
            calls.append((limit.time, root_moves, multipv))
            missing = {"incomplete": queen, "missing_anchor": anchor}.get(case)
            return super().analyse(board, limit, root_moves=[m for m in root_moves if m != missing], multipv=multipv)

    engine = ReviewEngine({"d1d5": 800, "d1d4": 500, "b2d4": 750 if case == "better_estimate" else 100})
    result = _review_plan(
        engine,
        chess.engine.Limit(time=0.015),
        reviews,
        ("d1d4", "b2d4"),
        outcomes,
        multipv=2 if case == "two_lines" else 3,
    )
    roots = [anchor, rook]
    if case not in {"already_scored", "no_capture", "no_threat", "two_lines"}:
        roots.append(queen)
    assert calls == [(0.015, roots, len(roots))]
    assert result == (case != "missing_anchor", 1)
    assert outcomes[0] == {"d1d4": (20, expected[0]), "b2d4": (30, expected[1])}
    assert outcomes[1] == {"d1d4": (10, 0), "b2d4": (10, -10)}


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("white", [True, False])
def test_stockfish_checks_both_attackers_without_an_extra_search(white):
    from stockfish_bot.policy import _review_plan

    empty, occupied = map(chess.Board, (_PAWN_COVERS_D4, _ROOK_ON_D4))
    if not white:
        empty, occupied = empty.mirror(), occupied.mirror()
    anchor, rook, queen = map(chess.Move.from_uci, ("d1d5", "d1d4", "b2d4") if white else ("d8d4", "d8d5", "b7d5"))
    reviews = [(0, empty, {anchor: 0}), (1, occupied, {rook: 0, queen: -10})]
    outcomes = [{rook.uci(): (0, -50), queen.uci(): (0, -50)}, {rook.uci(): (0, 0), queen.uci(): (0, -10)}]
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        assert _review_plan(
            engine, chess.engine.Limit(depth=6), reviews, (rook.uci(), queen.uci()), outcomes, multipv=3
        ) == (True, 1)
    assert outcomes[0][queen.uci()][1] < -50


@pytest.mark.parametrize(
    "clock, samples, expected, times",
    [
        (1200, 4, "d3d2", [0.035] * 4 + [0.015] * 2),
        (1200, 1, "d3d4", [0.035]),
        (5, 4, "d3d4", [0.05] * 2),
    ],
)
def test_review_spends_only_unused_slots_on_a_queen_capture(clock, samples, expected, times):
    # The first four engine boards show a free knight. Only the wider
    # tactical sample places a bishop on f6 that can recapture the queen.
    safe = "4k3/7p/8/8/3n4/3Q4/8/2K4R w - - 0 1"
    danger = "4k3/7p/5b2/8/3n4/3Q4/8/2K4R w - - 0 1"
    another = "4k3/6p1/5b2/8/3n4/3Q4/8/2K4R w - - 0 1"
    calls = []

    class ReviewEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append((limit.time, board.fen(), {m.uci() for m in root_moves}, multipv))
            self.scores = {"d3d4": -650 if board.bishops else 0, "d3d2": -20, "h1h2": -35}
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/3Q4/8/2K4R w - - 0 1",
        legal_actions=("d3d2", "d3d4", "h1h2"),
        positions=(safe,) * 14 + (danger, another),
        seconds_left=clock,
    )
    config = StockfishConfig(sample_count=samples, multipv=2, random_seed=8)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: ReviewEngine({}))
    assert order[0] == expected
    assert sorted(order) == sorted(belief.legal_actions)
    assert [t for t, *_ in calls] == pytest.approx(times)
    if expected == "d3d2":
        assert all(fen == safe for _, fen, *_ in calls[:4])
        checked = calls[-2][1]
        assert checked in (danger, another)
        assert calls[-2][1:] == (checked, {"d3d2", "h1h2"}, 1)
        assert calls[-1][1:] == (checked, {"d3d2", "d3d4"}, 2)


@pytest.mark.parametrize(
    "fen",
    [
        "4k3/7p/8/8/3n4/3Q4/8/2K4R w - - 0 1",  # No recapture.
        "4k3/7p/5b2/8/3n4/3Q4/8/2K4R w - - 0 1",  # Same position twice.
        "5k2/7p/5b2/8/3n4/3Q4/8/2K2R2 w - - 0 1",  # Bishop pinned to its king.
        "4k3/7p/5b2/8/3n4/2PQ4/8/2K4R w - - 0 1",  # Pawn guards d4.
        "4k3/7p/5b2/8/3r4/3Q4/8/2K4R w - - 0 1",  # Rook as target.
        "8/8/8/4k3/3n4/3Q4/8/2K4R w - - 0 1",  # Last enemy piece.
    ],
)
def test_queen_review_requires_a_legal_unsupported_loss(fen):
    from stockfish_bot.policy import _queen_risk

    board = chess.Board(fen)
    row = {"d3d4": (0, 0), "d3d2": (0, 0)}
    assert board.is_valid() and all(board.is_legal(chess.Move.from_uci(u)) for u in row)
    risky = chess.Board("4k3/7p/5b2/8/3n4/3Q4/8/2K4R w - - 0 1")
    assert _queen_risk(None, chess.engine.Limit(depth=1), [risky, board], tuple(row), [row, row]) is None
    assert board.fen() == fen and not board.move_stack


@pytest.mark.parametrize(
    "swing, complete, score",
    [(None, False, None), (399, True, None), (400, True, -400), (900, True, -450), (900, False, None)],
)
def test_queen_review_requires_comparable_scores_on_the_same_board(swing, complete, score):
    from stockfish_bot.policy import _CaptureRisk, _queen_risk

    class Comparison(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            if multipv == 1:
                if swing is None:
                    return []
                return super().analyse(board, limit, root_moves=root_moves, multipv=1)
            # The first search score is deliberately on a different scale.
            self.scores = {"d3d2": -500, "d3d4": -500 - swing}
            return super().analyse(board, limit, root_moves=root_moves, multipv=2 if complete else 1)

    board = chess.Board("4k3/7p/5b2/8/3n4/3Q4/8/2K4R w - - 0 1")
    row = {"d3d4": (0, 0), "d3d2": (0, 0)}
    engine = Comparison({"d3d2": 900})
    other = chess.Board("4k3/6p1/5b2/8/3n4/3Q4/8/2K4R w - - 0 1")
    risk = _queen_risk(engine, chess.engine.Limit(depth=1), [board, other], ("a2a3", *row), [row, row])
    assert risk == (_CaptureRisk("d3d4", (0, 1), score) if score is not None else None)
    assert not board.move_stack and not other.move_stack


def test_queen_review_expires_when_a_refusal_eliminates_the_defender():
    from stockfish_bot.policy import _attempt_plan, _CaptureRisk

    # Only the first board permits the pawn push. Its refusal leaves just
    # one supporting position, so the extra loss no longer applies.
    outcomes = [
        {"d3d4": (200, 0), "a2a3": (0, 0)},
        {"d3d4": (200, 0), "h1h2": (0, 0)},
    ]
    actions = ("d3d4", "a2a3", "h1h2")
    assert _attempt_plan(actions, outcomes, {}, 65)[0] == "d3d4"
    risk = _CaptureRisk("d3d4", (0, 1), -450)
    assert _attempt_plan(actions, outcomes, {}, 65, risk=risk) == ("a2a3", "d3d4", "h1h2")


_PRIZE = "7k/7p/n7/3q4/8/8/3R4/2K5 w - - 0 1"
_BLOCKED = "1q5k/7p/8/8/3n4/8/3R4/2K5 w - - 0 1"
_QUIET = "1q5k/7p/n7/8/8/8/3R4/2K5 w - - 0 1"
_ATTACKED = "1q5k/7p/5n2/8/8/8/3R4/2K5 w - - 0 1"


@pytest.mark.parametrize(
    "rule, clock, samples, public_capture, expected, times",
    [
        ("cincinnati", 1200, 4, False, "d2a2", [0.035] * 4 + [0.015] * 2),
        ("berkeley", 1200, 4, False, "d2a2", [0.035] * 4 + [0.015] * 2),
        ("cincinnati", 1200, 4, True, "d2d5", [0.035] * 4),
        ("cincinnati", 1200, 1, False, "d2d5", [0.035]),
        ("cincinnati", 5, 4, False, "d2d5", [0.05] * 2),
    ],
)
def test_review_checks_a_possible_empty_landing(rule, clock, samples, public_capture, expected, times):
    from stockfish_bot.evidence import Event

    # One of the first four boards allows the rook through to a queen.
    # On two other boards the route is open but the square is empty.
    calls = []

    class ReviewEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            assert all(board.is_legal(m) for m in root_moves)
            calls.append((limit.time, board.fen(), {m.uci() for m in root_moves}, multipv))
            self.scores = {"d2d5": -650 if board.knights & chess.BB_F6 else 0, "d2a2": -10, "d2b2": -20, "d2c2": -30}
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/3R4/2K5 w - - 0 1",
        legal_actions=("d2d5", "d2a2", "d2b2", "d2c2"),
        positions=(_BLOCKED,) * 7 + (_PRIZE,) + (_BLOCKED,) * 6 + (_QUIET, _ATTACKED),
        events=(Event(False, capture_square=chess.D5 if public_capture else None),),
        seconds_left=clock,
        ruleset=rule,
    )
    config = StockfishConfig(sample_count=samples, multipv=2, random_seed=8)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: ReviewEngine({}))
    assert order[0] == expected
    assert sorted(order) == sorted(belief.legal_actions)
    assert [t for t, *_ in calls] == pytest.approx(times)
    if expected == "d2a2":
        assert [fen for _, fen, *_ in calls[:4]] == [_PRIZE, _BLOCKED, _BLOCKED, _BLOCKED]
        assert calls[-2][1:] == (_ATTACKED, {"d2a2", "d2b2", "d2c2"}, 1)
        assert calls[-1][1:] == (_ATTACKED, {"d2a2", "d2d5"}, 2)


def test_speculative_review_cannot_replace_a_capture_with_a_move_through_the_target():
    # Stockfish prefers Rd7 to Rd5 when the knight could take on d5.
    # Rd7 fails on the very board that predicted a queen on d5.
    prize = "7k/7p/n7/3q4/8/8/3R4/6K1 w - - 0 1"
    blocked = "1q5k/7p/8/8/3n4/8/3R4/6K1 w - - 0 1"
    quiet = "1q5k/7p/n7/8/8/8/3R4/6K1 w - - 0 1"
    danger = "1q5k/7p/8/8/8/4n3/3R4/6K1 w - - 0 1"
    calls = []

    class ReviewEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append((board.fen(), {m.uci() for m in root_moves}))
            self.scores["d2d5"] = -650 if board.knights & chess.BB_E3 else 0
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/3R4/6K1 w - - 0 1",
        legal_actions=("d2d5", "d2d7", "d2a2", "d2b2", "d2c2"),
        positions=(blocked,) * 7 + (prize,) + (blocked,) * 6 + (quiet, danger),
        ruleset="cincinnati",
    )
    engine = ReviewEngine({"d2d7": -5, "d2b2": -10, "d2a2": -350, "d2c2": -350})
    config = StockfishConfig(multipv=2, random_seed=8)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: engine)
    assert calls[-1] == (danger, {"d2d7", "d2d5"})
    assert order[0] == "d2d5"


@pytest.mark.parametrize(
    "prize, first, second, score",
    [
        (_PRIZE, _ATTACKED, _ATTACKED, None),  # Duplicate quiet board.
        (_PRIZE, _ATTACKED, _QUIET, 0),  # Two engine boards.
        (_PRIZE.replace("q", "b"), _ATTACKED, _QUIET, None),  # Minor target.
        (_PRIZE, "1q3k2/7p/5n2/8/8/8/3R4/2K2R2 w - - 0 1", _QUIET, None),  # Pinned knight.
    ],
)
def test_speculative_capture_requires_a_legal_threat_and_distinct_quiet_boards(prize, first, second, score):
    from stockfish_bot.policy import _speculative_capture_risk

    boards = [chess.Board(fen) for fen in (prize, first, second)]
    actions = ("d2d5", "d2a2")
    rows = [{a: (0, s) for a in actions} for s in (0, None, score)]
    assert all(b.is_valid() and all(b.is_legal(chess.Move.from_uci(a)) for a in actions) for b in boards)
    assert _speculative_capture_risk(None, chess.engine.Limit(depth=1), boards, actions[0], rows) is None
    assert all(not b.move_stack for b in boards)


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
def test_stockfish_confirms_the_danger_of_an_empty_landing():
    from stockfish_bot.policy import _speculative_capture_risk

    # Engine versions disagree on the precise value of a rook in a
    # lost ending. Use a forced mate as the alternative on the open file.
    boards = [
        chess.Board("7k/6pp/n7/3q4/8/8/3R4/2K5 w - - 0 1"),
        chess.Board("7k/q5pp/8/8/5n2/8/3R4/2K5 w - - 0 1"),
        chess.Board("7k/q5pp/n7/8/8/8/3R4/2K5 w - - 0 1"),
    ]
    assert boards[1].san(chess.Move.from_uci("d2d8")) == "Rd8#"
    rows = [
        {u: (0, score) for u in ("d2d5", "d2a2", "d2d8") if board.is_legal(chess.Move.from_uci(u))}
        for board, score in zip(boards, (0, None, None))
    ]
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        risk = _speculative_capture_risk(engine, chess.engine.Limit(depth=6), boards, "d2d5", rows)
    assert risk and risk.uci == "d2d5" and risk.positions == (1, 2) and risk.score <= -400
    assert all(not b.move_stack for b in boards)


_CLEAR_FILE = "7k/7p/n7/8/8/8/3R4/6K1 w - - 0 1"
_ROOK_PRIZE = "7k/7p/8/3n4/8/8/3R4/6K1 w - - 0 1"
_PAWN_TAKES = "7k/8/n3p3/8/8/8/3R4/6K1 w - - 0 1"
_KING_TAKES = "8/7p/n3k3/8/8/8/3R4/6K1 w - - 0 1"
_KNIGHT_TAKES = "7k/7p/5n2/8/8/8/3R4/6K1 w - - 0 1"


@pytest.mark.parametrize(
    "rule, threat, clock, samples, capture, alternative, expected, times",
    [
        ("wild16", _PAWN_TAKES, 60, 4, False, "d2a2", "d2a2", [0.035] * 4 + [0.015] * 2),
        ("berkeley", _KING_TAKES, 60, 4, False, "d2a2", "d2a2", [0.035] * 4 + [0.015] * 2),
        ("cincinnati", _PAWN_TAKES, 60, 4, False, "g1h1", "d2d5", [0.035] * 4 + [0.015] * 2),
        ("wild16", _KING_TAKES, 60, 4, True, "d2a2", "d2d5", [0.035] * 4),
        ("wild16", _PAWN_TAKES, 60, 1, False, "d2a2", "d2d5", [0.035]),
        ("wild16", _PAWN_TAKES, 5, 4, False, "d2a2", "d2d5", [0.05] * 2),
    ],
)
def test_review_of_an_open_rook_route(rule, threat, clock, samples, capture, alternative, expected, times):
    from stockfish_bot.evidence import Event

    calls = []

    class ReviewEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            assert all(board.is_legal(move) for move in root_moves)
            calls.append((limit.time, board.fen(), {m.uci() for m in root_moves}, multipv))
            self.scores = {"d2d5": -650 if board.fen() == threat else 100, alternative: 10}
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    # The route is open in every sample. Only the wider tactical sample
    # shows an enemy taking the rook. Keep the original plan if the
    # proposed replacement moves the king instead of this rook.
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/3R4/6K1 w - - 0 1",
        legal_actions=("d2d5", "d2a2", "g1h1"),
        positions=(_ROOK_PRIZE,) * 14 + (_KNIGHT_TAKES, threat),
        events=(Event(False, capture_square=chess.D5 if capture else None),),
        seconds_left=clock,
        ruleset=rule,
    )
    config = StockfishConfig(sample_count=samples, multipv=2, random_seed=8)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: ReviewEngine({}))
    assert order[0] == expected
    assert sorted(order) == sorted(belief.legal_actions)
    assert [t for t, *_ in calls] == pytest.approx(times)
    if len(calls) > 4:
        assert all(fen == _ROOK_PRIZE for _, fen, *_ in calls[:4])
        assert calls[-2][1:] == (threat, {"d2a2", "g1h1"}, 1)
        assert calls[-1][1:] == (threat, {alternative, "d2d5"}, 2)


@pytest.mark.parametrize(
    "safe, threat, score",
    [
        (_ROOK_PRIZE, "7k/8/n3p3/8/8/8/1b1R4/6K1 w - - 0 1", 10),  # Bishop blocks Ra2.
        ("7k/8/8/3p4/8/8/n2R4/6K1 w - - 0 1", _PAWN_TAKES, -10),  # Rxa2 lacks a MultiPV line.
    ],
)
def test_rook_replacement_needs_a_reported_score_and_an_open_route_on_the_reviewed_board(safe, threat, score):
    calls = []

    class ReviewEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            self.scores = {"d2d5": -650 if board.fen() == threat else 260, "d2a2": score}
            lines = super().analyse(board, limit, root_moves=root_moves, multipv=multipv)
            calls.append([line["pv"][0].uci() for line in lines])
            return lines

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/3R4/6K1 w - - 0 1",
        legal_actions=("d2d5", "d2a2", "g1h1"),
        positions=(safe,) * 14 + (_KNIGHT_TAKES, threat),
    )
    config = StockfishConfig(multipv=2, random_seed=8)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: ReviewEngine({}))
    assert len(calls) == 6
    assert all(("d2a2" in roots) == (score > 0) for roots in calls[:4])
    assert order[0] == "d2d5"


def test_rook_review_skips_a_move_that_all_samples_agree_is_quiet():
    calls = []

    class CountingEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append(limit.time)
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/3R4/6K1 w - - 0 1",
        legal_actions=("d2d5", "d2a2", "g1h1"),
        positions=(_CLEAR_FILE,) * 14 + (_PAWN_TAKES, _KING_TAKES),
    )
    config = StockfishConfig(multipv=2, random_seed=8)
    engine = CountingEngine({"d2d5": 250, "d2a2": 10})
    order = ranked_actions(belief, config=config, engine_factory=lambda _: engine)
    assert order[0] == "d2d5"
    assert calls == pytest.approx([0.035] * 4)


@pytest.mark.parametrize(
    "first, second",
    [
        (_PAWN_TAKES, _CLEAR_FILE),  # Only one position allows a reply.
        (_KING_TAKES, _KING_TAKES[:-3] + "5 3"),  # Same placement, different counters.
        (_KNIGHT_TAKES, "7k/7p/8/8/8/4n3/3R4/6K1 w - - 0 1"),  # Neither is a pawn or king.
        (_KNIGHT_TAKES, "4k3/8/n3p3/8/8/8/3R4/4R1K1 w - - 0 1"),  # Pinned pawn.
        (_KNIGHT_TAKES, "8/7p/n3k3/8/2P5/8/3R4/6K1 w - - 0 1"),  # King cannot take.
        (_KNIGHT_TAKES, "7k/8/4p3/3n4/8/8/3R4/6K1 w - - 0 1"),  # Occupied square.
    ],
)
def test_rook_review_requires_two_distinct_legal_captures_including_a_pawn_or_king(first, second):
    from stockfish_bot.policy import _rook_risk

    boards = [chess.Board(fen) for fen in (first, second)]
    row = {"d2d5": (0, 0), "d2a2": (0, 0)}
    assert all(b.is_valid() and all(b.is_legal(chess.Move.from_uci(u)) for u in row) for b in boards)
    assert _rook_risk(None, chess.engine.Limit(depth=1), boards, "d2d5", [row, row]) is None
    assert [board.fen() for board in boards] == [first, second]
    assert all(not b.move_stack for b in boards)


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
def test_stockfish_checks_the_pawn_capture_board_even_when_it_comes_second():
    from stockfish_bot.policy import _rook_risk

    boards = [chess.Board(_KNIGHT_TAKES), chess.Board("7k/6pp/4p3/8/8/8/3R4/6K1 w - - 0 1")]
    row = {"d2d5": (0, 0), "d2d8": (0, 0)}
    assert boards[1].san(chess.Move.from_uci("d2d8")) == "Rd8#"
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        risk = _rook_risk(engine, chess.engine.Limit(depth=6), boards, "d2d5", [row, row])
    assert risk and risk.positions == (1, 0) and risk.score <= -400
    assert all(not b.move_stack for b in boards)


_PAWN_APPROACH = "7k/6pp/p7/3p4/8/4R3/P7/6K1 w - - 0 1"
_ROOK_THREAT = "7k/6pp/p7/8/3p4/4R3/P7/6K1 w - - 0 1"
_SECOND_THREAT = "7k/6pp/1p6/8/3p4/4R3/P7/6K1 w - - 0 1"


@pytest.mark.parametrize(
    "rule, clock, samples, pawn_call, expected, times",
    [
        ("cincinnati", 60, 4, False, "e3f3", [0.035] * 4 + [0.015] * 2),
        ("wild16", 60, 4, False, "e3f3", [0.035] * 4 + [0.015] * 2),
        ("berkeley", 60, 4, False, "e3f3", [0.035] * 4 + [0.015] * 2),
        ("cincinnati", 60, 4, True, "a2a3", [0.035] * 4),
        ("cincinnati", 60, 1, False, "a2a3", [0.035]),
        ("cincinnati", 5, 4, False, "a2a3", [0.05] * 2),
    ],
)
def test_quiet_push_can_leave_a_stationary_rook_exposed(rule, clock, samples, pawn_call, expected, times):
    from stockfish_bot.evidence import Event

    calls = []

    class ReviewEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            assert all(board.is_legal(move) for move in root_moves)
            calls.append((limit.time, board.fen(), {move.uci() for move in root_moves}))
            self.scores = {"a2a3": -500 if board.pawns & chess.BB_D4 else 100, "e3f3": 20}
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/4R3/P7/6K1 w - - 0 1",
        legal_actions=("a2a3", "e3f3", "a2a4"),
        positions=(_PAWN_APPROACH,) * 14 + (_ROOK_THREAT, _SECOND_THREAT),
        events=(Event(False, has_pawn_capture=pawn_call),),
        seconds_left=clock,
        ruleset=rule,
    )
    config = StockfishConfig(sample_count=samples, multipv=2, random_seed=8)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: ReviewEngine({}))
    assert order[0] == expected
    assert sorted(order) == sorted(belief.legal_actions)
    assert [t for t, *_ in calls] == pytest.approx(times)
    if expected == "e3f3":
        assert order[1] == "a2a3"
        assert all(fen == _PAWN_APPROACH for _, fen, _ in calls[:4])
        assert [fen for _, fen, _ in calls[4:]] == [_ROOK_THREAT, _SECOND_THREAT]
        assert all(moves == {"a2a3", "e3f3"} for _, _, moves in calls[4:])


def test_a_speculative_attack_does_not_bring_the_queen_off_its_home_rank():
    safe = "7k/6pp/p7/5n2/8/8/P7/3Q2K1 w - - 0 1"
    threats = (
        "7k/6pp/p7/8/8/8/P4n2/3Q2K1 w - - 0 1",
        "7k/6pp/1p6/8/8/8/P4n2/3Q2K1 w - - 0 1",
    )
    calls = []

    class HomeEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append(board.fen())
            self.scores = {"a2a3": 100 if board.fen() == safe else -800, "d1d2": 10}
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/P7/3Q2K1 w - - 0 1",
        legal_actions=("a2a3", "d1d2", "a2a4"),
        positions=(safe,) * 14 + threats,
    )
    config = StockfishConfig(multipv=2, random_seed=8)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: HomeEngine({}))
    assert order[0] == "a2a3"
    assert calls == [safe] * 4


@pytest.mark.parametrize(
    "second",
    [
        _ROOK_THREAT[:-3] + "1 2",  # Same placement, different counters.
        _PAWN_APPROACH,  # No second capture.
        "7k/6pp/1p6/8/5p2/4R3/P7/6K1 w - - 0 1",  # Different pawn route.
        "3k4/6pp/p7/8/3p4/4R3/P7/3R2K1 w - - 0 1",  # Pinned pawn.
        "7k/6pp/p7/8/3p4/p3R3/P7/6K1 w - - 0 1",  # The push is blocked.
        "7k/6pp/p7/8/3p2p1/4R3/P7/6K1 w - - 0 1",  # The escape is attacked too.
    ],
)
def test_stationary_piece_needs_the_same_capture_and_a_safe_exit_on_both_boards(second):
    from stockfish_bot.policy import _major_escape

    assert chess.Board(second).is_valid()
    push, escape = map(chess.Move.from_uci, ("a2a3", "e3f3"))
    samples = [chess.Board(_PAWN_APPROACH)]
    result = _major_escape(None, chess.engine.Limit(depth=1), [_ROOK_THREAT, second], push, [escape], 2, samples)
    assert result is None


def test_two_review_boards_cannot_override_a_more_exposed_escape_in_the_tactical_sample():
    from stockfish_bot.policy import _major_escape

    # The full pool permits d4xe3. On the two tactical boards a different
    # pawn can take the escaping rook on f3 instead.
    positions = [_ROOK_THREAT, _SECOND_THREAT]
    push, escape = map(chess.Move.from_uci, ("a2a3", "e3f3"))
    samples = [chess.Board(fen.replace("3p4", "6p1")) for fen in positions]
    before = [b.fen() for b in samples]
    assert _major_escape(None, chess.engine.Limit(depth=1), positions, push, [escape], 2, samples) is None
    assert [b.fen() for b in samples] == before
    assert all(not b.move_stack for b in samples)


@pytest.mark.parametrize(
    "second, expected",
    [
        ({"a2a3": 800, "e3f3": 1200, "e3d3": 850}, "e3f3"),
        ({"a2a3": 800, "e3f3": 1199, "e3d3": 850}, None),
        ({"a2a3": 800, "e3f3": 1200, "e3d3": 1300}, None),
        (None, None),
    ],
)
def test_both_searches_must_agree_on_the_same_escape_with_a_clear_margin(second, expected):
    from stockfish_bot.policy import _major_escape

    class Comparison(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            assert multipv == len(root_moves) == 3
            if board.fen() == _SECOND_THREAT:
                if not second:
                    return []
                self.scores = second
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    engine = Comparison({"a2a3": -500, "e3f3": -100, "e3d3": -300})
    push, *escapes = map(chess.Move.from_uci, ("a2a3", "e3f3", "e3d3"))
    positions = [_ROOK_THREAT, _SECOND_THREAT]
    samples = [chess.Board(_PAWN_APPROACH)]
    assert _major_escape(None, chess.engine.Limit(depth=1), positions, push, escapes, 2, samples) is None
    assert _major_escape(engine, chess.engine.Limit(depth=1), positions, push, escapes, 3, samples) == expected


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("piece", ["R", "Q"])
def test_stockfish_can_save_a_major_piece_with_a_back_rank_mate(piece):
    from stockfish_bot.policy import _major_escape

    positions = [fen.replace("R", piece) for fen in (_ROOK_THREAT, _SECOND_THREAT)]
    push, escape = map(chess.Move.from_uci, ("a2a3", "e3e8"))
    assert all(chess.Board(fen).san(escape).endswith("#") for fen in positions)
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        samples = [chess.Board(positions[0])]
        assert _major_escape(engine, chess.engine.Limit(depth=6), positions, push, [escape], 2, samples) == "e3e8"


_FILE_BLOCKED = "7k/6pp/8/8/3p4/8/3R4/6K1 w - - 0 1"
_FILE_OPEN = "7k/6pp/8/8/p7/8/3R4/6K1 w - - 0 1"
_LEFT_ATTACK = "7k/6pp/2p5/8/8/8/3R4/6K1 w - - 0 1"
_RIGHT_ATTACK = "7k/6pp/4p3/8/8/8/3R4/6K1 w - - 0 1"


@pytest.mark.parametrize(
    "rule, seconds, pawn_call, expected, times",
    [
        ("berkeley", 60, False, "d2a2", [0.035] * 4 + [0.015] * 2),
        ("cincinnati", 10, False, "d2a2", [0.035] * 4 + [0.015] * 2),
        ("wild16", 60, False, "d2a2", [0.035] * 4 + [0.015] * 2),
        ("wild16", 60, True, "d2d5", [0.035] * 4),
        ("cincinnati", 5, False, "d2a2", [0.05] * 2),
        ("berkeley", 2, False, "d2d5", []),
    ],
)
def test_unscored_rook_route_uses_only_two_spare_searches(rule, seconds, pawn_call, expected, times):
    from stockfish_bot.evidence import Event

    calls = []

    class ReviewEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            assert all(board.is_legal(m) for m in root_moves)
            if board.fen() == _FILE_BLOCKED:
                # All four searches disagree on the best move. None can
                # evaluate Rd5, which then wins the original ranking.
                top = ("d2a2", "g1h1", "g1h2", "g1g2")[len(calls)]
                self.scores = {"d2a2": 30, top: 600}
            else:
                assert multipv == 2
                assert {m.uci() for m in root_moves} == {"d2a2", "d2d5"}
                self.scores = {"d2a2": 500}
            calls.append((board.fen(), limit.time))
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    positions = [_FILE_OPEN] * 16
    for i, fen in zip(random.Random(8).sample(range(16), 16), [_FILE_BLOCKED] * 4 + [_LEFT_ATTACK, _RIGHT_ATTACK]):
        positions[i] = fen
    belief = BeliefState(
        chess.WHITE,
        "8/8/8/8/8/8/3R4/6K1 w - - 0 1",
        ("d2d5", "d2a2", "g1g2", "g1h1", "g1h2"),
        positions=tuple(positions),
        seconds_left=seconds,
        events=(Event(False, has_pawn_capture=pawn_call),),
        ruleset=rule,
    )
    config = StockfishConfig(random_seed=8, multipv=3)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: ReviewEngine({}))
    assert order[0] == expected
    assert sorted(order) == sorted(belief.legal_actions)
    assert [t for _, t in calls] == pytest.approx(times)
    if len(calls) > 4:
        assert [fen for fen, _ in calls[4:]] == [_LEFT_ATTACK, _RIGHT_ATTACK]
        assert order[1] == "d2d5"


def _unscored_case(fens, plan, lines):
    boards = [chess.Board(fen) for fen in fens]
    assert all(board.is_valid() for board in boards)
    rows = [{u: (0, None) for u in plan if board.is_legal(chess.Move.from_uci(u))} for board in boards]
    scores = {chess.Move.from_uci(u): 0 for u in lines}
    return [(0, boards[0], scores)], boards, rows, plan


@pytest.mark.parametrize(
    "second, expected",
    [
        ({"d2d5": 0, "d2a2": 400, "d2b2": 450}, "d2a2"),
        ({"d2d5": 0, "d2a2": 399, "d2b2": 450}, "d2b2"),
        ({"d2d5": 0, "d2a2": 399, "d2b2": 399}, "d2d5"),
        (None, "d2d5"),
    ],
)
def test_unscored_retry_compares_shortfalls_within_each_search(second, expected):
    from stockfish_bot.policy import _review_unscored_major

    class Comparison(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            assert len(root_moves) == multipv == 3
            if board.pawns & chess.BB_E6:
                if second is None:
                    return []
                self.scores = second
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    # The concealed e2 pawn covers f1 in all three positions. Preserve
    # the planned king probe before changing its fallback.
    plan = ("g1f1", "d2d5", "d2a2", "d2b2")
    fens = [fen.replace("3R4", "3Rp3") for fen in (_FILE_BLOCKED, _LEFT_ATTACK, _RIGHT_ATTACK)]
    case = _unscored_case(fens, plan, ("d2a2", "d2b2"))
    assert all("g1f1" not in row for row in case[2])
    engine = Comparison({"d2d5": -1000, "d2a2": -200, "d2b2": -400})
    result = _review_unscored_major(engine, chess.engine.Limit(depth=6), *case, 3)
    assert result[:2] == ("g1f1", expected)
    assert sorted(result) == sorted(plan)
    assert [b.fen() for b in case[1]] == fens
    assert not any(b.move_stack for b in case[1])


@pytest.mark.parametrize(
    "fens, plan, lines, width",
    [
        ([_FILE_BLOCKED, _LEFT_ATTACK, _LEFT_ATTACK], ("d2d5", "d2a2"), ("d2a2",), 2),
        ([_FILE_BLOCKED, _LEFT_ATTACK, _FILE_OPEN], ("d2d5", "d2a2"), ("d2a2",), 2),
        ([_FILE_OPEN, _LEFT_ATTACK, _RIGHT_ATTACK], ("d2d5", "d2a2"), ("d2a2",), 2),
        ([_FILE_BLOCKED, _LEFT_ATTACK, _RIGHT_ATTACK], ("d2d5", "d2a2"), (), 2),
        ([_FILE_BLOCKED, _LEFT_ATTACK, _RIGHT_ATTACK], ("d2d5", "g1f1"), ("g1f1",), 2),
        ([_FILE_BLOCKED, _LEFT_ATTACK, _RIGHT_ATTACK], ("d2d5", "d2a2", "d2b2"), ("d2a2", "d2b2"), 2),
        ([_FILE_BLOCKED, _LEFT_ATTACK, _RIGHT_ATTACK], ("d2d6", "d2d5", "d2a2"), ("d2a2",), 2),
        # A pawn on b3 takes an apparently safe Ra2.
        (
            [_FILE_BLOCKED, _LEFT_ATTACK, _RIGHT_ATTACK, "7k/6pp/8/8/8/1p6/3R4/6K1 w - - 0 1"],
            ("d2d5", "d2a2"),
            ("d2a2",),
            2,
        ),
    ],
)
def test_unscored_review_needs_two_surviving_threats_and_a_safe_reported_route(fens, plan, lines, width):
    from stockfish_bot.policy import _review_unscored_major

    case = _unscored_case(fens, plan, lines)
    assert _review_unscored_major(None, chess.engine.Limit(depth=6), *case, width) is None
    assert [b.fen() for b in case[1]] == fens


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("piece", ["R", "Q"])
def test_stockfish_rejects_an_unscored_major_sacrifice(piece):
    from stockfish_bot.policy import _review_unscored_major

    fens = [fen.replace("R", piece) for fen in (_FILE_BLOCKED, _LEFT_ATTACK, _RIGHT_ATTACK)]
    case = _unscored_case(fens, ("d2d5", "d2a2"), ("d2a2",))
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        result = _review_unscored_major(engine, chess.engine.Limit(depth=6), *case, 2)
    assert result == ("d2a2", "d2d5")


def test_fallback_prefers_a_king_flight_to_an_unconfirmed_major_block():
    from dataclasses import replace

    from stockfish_bot.evidence import Event

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/Q7/8/8/3K4 w - - 0 1",
        legal_actions=("a4d4", "d1c1"),
        events=(Event(False, checks=("CHECK_FILE",)),),
    )
    assert fallback_ranked_actions(belief)[0] == "d1c1"
    recapture = Event(False, checks=("CHECK_FILE",), capture_square=chess.D4)
    assert fallback_ranked_actions(replace(belief, events=(recapture,)))[0] == "a4d4"


@pytest.mark.parametrize("clock,second", [(100, "c7e7"), (5, "d8d7")])
def test_checking_pawn_defense_survives_a_refuted_king_capture(clock, second):
    from stockfish_bot.evidence import Event

    # The only sample permits Kxe7. If that attempt fails, Qxe7 still
    # stops the imminent promotion. On a short clock keep the fast plan.
    belief = BeliefState(
        color=chess.BLACK,
        visible_fen="3k1r2/2q5/8/8/8/8/8/8 b - - 0 1",
        legal_actions=("d8d7", "d8e7", "c7e7"),
        positions=("3k1r2/2q1P3/8/8/8/8/8/6K1 b - - 0 1",),
        ruleset="cincinnati",
        seconds_left=clock,
        events=(Event(False, checks=("CHECK_LONG_DIAGONAL",)),),
    )
    engine = FakeEngine({"d8e7": -200})
    order = ranked_actions(belief, config=StockfishConfig(), engine_factory=lambda _: engine)
    assert order[:2] == ("d8e7", second)
    assert sorted(order) == sorted(belief.legal_actions)


@pytest.mark.parametrize("ruleset", ["berkeley", "cincinnati", "wild16"])
@pytest.mark.parametrize("mirror", [False, True])
def test_king_probe_prices_rare_success_but_keeps_supported_and_announced_captures(ruleset, mirror):
    from dataclasses import replace

    from stockfish_bot.evidence import Event

    # All samples agree on a rook next to the king. In fifteen of them
    # a hidden pawn defends the rook, so the escape to d1 is more reliable.
    safe = chess.Board("k7/8/8/8/5p2/8/4r3/4K3 w - - 0 1")
    guarded = chess.Board("k7/8/8/8/8/5p2/4r3/4K3 w - - 0 1")
    visible = chess.Board("8/8/8/8/8/8/8/4K3 w - - 0 1")
    take, escape = "e1e2", "e1d1"
    if mirror:
        safe, guarded, visible = safe.mirror(), guarded.mirror(), visible.mirror()
        take, escape = "e8e7", "e8d8"
    for board in (safe, guarded):
        assert board.is_valid() and board.is_check()
        assert board.is_legal(chess.Move.from_uci(escape))
        assert board.is_legal(chess.Move.from_uci(take)) == (board is safe)

    check = Event(False, checks=("CHECK_FILE",))
    belief = BeliefState(
        color=visible.turn,
        visible_fen=visible.fen(),
        legal_actions=(take, escape),
        ruleset=ruleset,
        events=(check,),
        positions=(safe.fen(),) + (guarded.fen(),) * 15,
    )

    def rank(view):
        return ranked_actions(view, config=StockfishConfig(random_seed=12), engine_factory=lambda _: FakeEngine({}))

    assert rank(belief) == (escape, take)
    supported = replace(belief, positions=(safe.fen(),) * 15 + (guarded.fen(),))
    assert rank(supported) == (take, escape)
    announced = replace(check, capture_square=chess.Move.from_uci(take).to_square)
    assert rank(replace(belief, events=(announced,))) == (take, escape)


@pytest.mark.parametrize(
    "check,probe,flight,first,fen",
    [
        ("CHECK_FILE", "c3c4", "c3b3", "c3b4", "2r4k/8/8/8/p7/2K5/8/8 w - - 0 1"),
        ("CHECK_RANK", "c3d3", "c3c2", "c3d2", "7k/8/8/8/8/1pK4r/8/8 w - - 0 1"),
    ],
)
def test_refuted_king_plan_prefers_flight_without_changing_the_no_engine_fallback(check, probe, flight, first, fen):
    from dataclasses import replace

    from stockfish_bot.evidence import Event

    board = chess.Board(fen)
    assert board.is_valid() and board.is_check()
    assert [m for m in (first, probe, flight) if board.is_legal(chess.Move.from_uci(m))] == [first]
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/2K5/8/8 w - - 0 1",
        legal_actions=(first, probe, flight),
        events=(Event(False, checks=(check,)),),
        positions=(fen,),
    )
    assert ranked_actions(belief, engine_factory=lambda _: FakeEngine({})) == (first, flight, probe)
    short = ranked_actions(replace(belief, seconds_left=2))
    assert short == fallback_ranked_actions(belief)
    assert short.index(probe) < short.index(flight)


_CHECKED_FLIGHTS = (
    "3r3k/8/5p2/8/3K4/8/8/8 w - - 0 1",
    "3r2k1/8/5p2/8/3K4/8/8/8 w - - 0 1",
)


def _checked_flight_view():
    from stockfish_bot.evidence import Event

    # Both boards allow Ke4 and Kc3. The pawn guards e5, which the
    # geometric fallback would otherwise try before c3.
    return BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/3K4/8/8/8 w - - 0 1",
        legal_actions=("d4e4", "d4e5", "d4c3"),
        positions=_CHECKED_FLIGHTS,
        events=(Event(False, checks=("CHECK_FILE",)),),
        seconds_left=60,
    )


@pytest.mark.parametrize(
    "seconds, samples, report, prefer",
    [
        (60, 2, "both", True),
        (10, 2, "both", True),
        (5, 2, "both", False),
        (60, 1, "both", False),
        (60, 2, "one", False),
        (60, 2, "mated", False),
    ],
)
def test_flight_retry_requires_a_majority_of_reported_uci_lines(seconds, samples, report, prefer):
    from dataclasses import replace

    calls = []

    class FlightEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append(limit.time)
            assert all(board.is_legal(move) for move in root_moves)
            lines = super().analyse(board, limit, root_moves=root_moves, multipv=multipv)
            if len(calls) == 2:
                if report == "one":
                    return lines[:1]
                if report == "mated":
                    lines[-1]["score"] = chess.engine.PovScore(chess.engine.Mate(-1), chess.WHITE)
            return lines

    belief = replace(_checked_flight_view(), seconds_left=seconds)
    first, unsupported, escape = belief.legal_actions
    assert fallback_ranked_actions(belief) == (first, unsupported, escape)
    order = ranked_actions(
        belief,
        config=StockfishConfig(sample_count=samples),
        engine_factory=lambda _: FlightEngine({first: 300}),
    )
    assert order == ((first, escape, unsupported) if prefer else (first, unsupported, escape))
    assert calls == [0.05] * samples


def test_king_can_still_try_an_announced_recapture_if_every_sample_guards_it():
    from dataclasses import replace

    from stockfish_bot.evidence import Event

    event = Event(False, checks=("CHECK_FILE",), capture_square=chess.E5)
    belief = replace(
        _checked_flight_view(),
        legal_actions=("d4e4", "d4e5", "d4e3"),
        positions=("3r3k/8/5p2/4n3/3Kn3/8/8/8 w - - 0 1", "3r2k1/8/5p2/4n3/3Kn3/8/8/8 w - - 0 1"),
        events=(event,),
    )
    first, capture, escape = belief.legal_actions
    assert ranked_actions(belief, engine_factory=lambda _: FakeEngine({first: 300})) == (first, capture, escape)


def test_unsupported_step_can_still_take_the_checker_on_a_diagonal():
    from dataclasses import replace

    from stockfish_bot.evidence import Event

    belief = replace(
        _checked_flight_view(),
        events=(Event(False, checks=("CHECK_LONG_DIAGONAL",)),),
        legal_actions=("d4e4", "d4e5", "d4c4"),
        positions=("7k/8/5b2/8/3K4/8/8/8 w - - 0 1", "6k1/8/5b2/8/3K4/8/8/8 w - - 0 1"),
    )
    for fen in belief.positions:
        board = chess.Board(fen)
        assert board.is_check() and not board.is_legal(chess.Move.from_uci("d4e5"))
    # An adjacent queen gives the same call as the distant bishop.
    alternate = chess.Board("7k/8/8/4q3/3K4/8/8/8 w - - 0 1")
    assert alternate.is_check() and alternate.is_legal(chess.Move.from_uci("d4e5"))
    assert ranked_actions(belief, engine_factory=lambda _: FakeEngine({"d4e4": 300})) == belief.legal_actions


@pytest.mark.parametrize("barrier", ["block", "recapture", "supported"])
def test_king_retry_keeps_intervening_tactical_options_in_place(barrier):
    from stockfish_bot.policy import _flight_retries

    first, blind, escape = "d4e4", "d4e5", "d4c3"
    middle = "b4d5" if barrier == "block" else "d4c4"
    flights = {first, blind, escape}
    if barrier == "supported":
        flights.add(middle)
    row = {u: (0, 0) for u in (first, middle, escape)}
    plan = (first, blind, middle, escape)
    assert _flight_retries(plan, [row], flights, {escape}) == plan


def test_flight_retries_preserve_the_last_live_branch_and_stable_order():
    from stockfish_bot.policy import _flight_retries

    plan = ("d4e4", "d4e5", "d4c5", "d4d5", "d4c3", "d4c4")
    rows = [{"d4e4": (0, 0), "d4c3": (0, 0)}, {"d4c5": (0, 0), "d4c4": (0, 0)}]
    assert _flight_retries(plan, rows, set(plan), {"d4c5", "d4c3", "d4c4"}) == (
        "d4e4", "d4e5", "d4c5", "d4c3", "d4c4", "d4d5",
    )


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("white", [True, False])
def test_real_uci_flight_retries_precede_an_unsupported_step(white):
    from dataclasses import replace

    belief = _checked_flight_view()
    if not white:
        belief = replace(
            belief,
            color=chess.BLACK,
            visible_fen=chess.Board(belief.visible_fen).mirror().fen(),
            positions=tuple(chess.Board(f).mirror().fen() for f in belief.positions),
            legal_actions=("d5e5", "d5e4", "d5c6"),
        )
    first, unsupported, escape = belief.legal_actions
    config = StockfishConfig(stockfish_path=shutil.which("stockfish"), random_seed=21, time_limit_seconds=0)
    order = ranked_actions(belief, config=config)
    assert set(order[:2]) == {first, escape}
    assert order[-1] == unsupported


def test_diagonal_pawn_check_still_allows_a_quiet_escape_along_the_diagonal():
    from stockfish_bot.evidence import Event

    board = chess.Board("7k/8/8/8/8/8/1p6/2K5 w - - 0 1")
    assert board.is_valid() and board.is_check() and board.is_legal(chess.Move.from_uci("c1d2"))
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/8/2K5 w - - 0 1",
        legal_actions=("c1b1", "c1d2"),
        events=(Event(False, checks=("CHECK_SHORT_DIAGONAL",)),),
    )
    assert fallback_ranked_actions(belief) == ("c1d2", "c1b1")


def test_king_probe_cost_cannot_promote_a_major_piece_block():
    from stockfish_bot.evidence import Event

    # Only one sample allows Kxe2. On the others the checker is on e8,
    # so a rook interposition is possible. Keep the tactical comparison.
    near = "7k/8/8/8/5p2/8/R3r3/4K3 w - - 0 1"
    far = "4r2k/8/8/8/5p2/8/R7/4K3 w - - 0 1"
    assert all(chess.Board(fen).is_valid() and chess.Board(fen).is_check() for fen in (near, far))
    assert chess.Board(far).is_legal(chess.Move.from_uci("a2e2"))
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/R7/4K3 w - - 0 1",
        legal_actions=("e1e2", "e1d1", "a2e2"),
        events=(Event(False, checks=("CHECK_FILE",)),),
        positions=(near,) + (far,) * 15,
    )
    order = ranked_actions(belief, config=StockfishConfig(random_seed=12), engine_factory=lambda _: FakeEngine({}))
    assert order[0] == "e1e2"


@pytest.mark.parametrize("ruleset", ["wild16", "cincinnati", "berkeley"])
@pytest.mark.parametrize("seconds", [2, 5, 60])
def test_recapture_bonus_does_not_promote_a_blocked_pawn_push(ruleset, seconds):
    from stockfish_bot.evidence import Event

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/3P4/8/8/1N2K3 w - - 0 1",
        positions=("4k3/8/8/3p4/3P4/8/8/1N2K3 w - - 0 1",),
        legal_actions=("d4d5", "b1c3"),
        ruleset=ruleset,
        seconds_left=seconds,
        events=(Event(False, capture_square=chess.D5),),
    )
    engine = FakeEngine({"b1c3": 0})
    assert ranked_actions(belief, engine_factory=lambda _: engine) == ("b1c3", "d4d5")
    assert engine.closed == (seconds >= 3)
    assert fallback_ranked_actions(belief) == ("b1c3", "d4d5")


def test_double_push_cannot_cross_a_capture_square_after_a_refusal():
    from stockfish_bot.evidence import Event
    from stockfish_bot.policy import _feasible_first

    board = chess.Board("4k3/1pp5/8/8/8/8/8/8 b - - 0 1")
    actions = ("b7b5", "b7b6", "c7b6", "e8d8")
    events = (Event(False, capture_square=chess.B6), Event(True, "c7d6", move_done=False))
    belief = BeliefState(chess.BLACK, board.fen(), actions, events=events)
    assert _feasible_first(belief, board, actions) == ("c7b6", "e8d8", "b7b5", "b7b6")


def test_blocked_double_push_cannot_interpose_on_the_checking_rank():
    from stockfish_bot.evidence import Event
    from stockfish_bot.policy import _feasible_first

    board = chess.Board("8/8/8/8/K7/8/3P4/8 w - - 0 1")
    actions = ("d2d4", "a4a5", "d2d3")
    capture = Event(False, checks=("CHECK_RANK",), capture_square=chess.D4)
    belief = BeliefState(chess.WHITE, board.fen(), actions, events=(capture,))
    assert _feasible_first(belief, board, actions) == ("a4a5", "d2d4", "d2d3")


def test_all_straight_promotions_are_blocked_but_a_diagonal_capture_stays_available():
    from stockfish_bot.evidence import Event
    from stockfish_bot.policy import _feasible_first

    board = chess.Board("4k3/8/8/8/8/8/pp6/8 b - - 0 1")
    pushes = ("a2a1q", "a2a1r", "a2a1b", "a2a1n")
    actions = pushes + ("b2a1q", "e8d8")
    belief = BeliefState(chess.BLACK, board.fen(), actions, events=(Event(False, capture_square=chess.A1),))
    assert _feasible_first(belief, board, actions) == ("b2a1q", "e8d8") + pushes


def test_only_the_latest_opponent_move_can_block_a_push():
    from stockfish_bot.evidence import Event
    from stockfish_bot.policy import _feasible_first

    board = chess.Board("8/8/8/8/8/8/3P4/4K3 w - - 0 1")
    actions = ("d2d4", "d2d3", "e1f1")
    captured = Event(False, capture_square=chess.D4)
    belief = BeliefState(chess.WHITE, board.fen(), actions, events=(captured,))
    assert _feasible_first(belief, board, actions) == ("d2d3", "e1f1", "d2d4")
    quiet = (captured, Event(True, "f1e1"), Event(False))
    belief = BeliefState(chess.WHITE, board.fen(), actions, events=quiet)
    assert _feasible_first(belief, board, actions) == actions


def _last_major_view(piece="Q"):
    boards = []
    for king in (chess.H6, chess.H7, chess.G8, chess.F8):
        for pawn in (chess.A7, chess.A6):
            board = chess.Board(f"8/8/8/2p4p/8/2{piece}5/3K4/8 w - - 0 1")
            board.set_piece_at(king, chess.Piece(chess.KING, chess.BLACK))
            board.set_piece_at(pawn, chess.Piece(chess.PAWN, chess.BLACK))
            assert board.is_valid() and not board.is_check()
            boards.append(board.fen())
    return BeliefState(
        color=chess.WHITE,
        visible_fen=f"8/8/8/8/8/2{piece}5/3K4/8 w - - 0 1",
        legal_actions=("c3c5", "c3d3", "c3b3", "c3e3"),
        positions=tuple(boards),
    )


@pytest.mark.parametrize("piece", ["Q", "R"])
@pytest.mark.parametrize(
    "clock,announced,expected",
    [(10, False, "c3d3"), (5, False, "c3c5"), (10, True, "c3c5")],
)
def test_last_major_can_stay_guarded_without_another_search(piece, clock, announced, expected):
    from dataclasses import replace

    from stockfish_bot.evidence import Event

    calls = []

    class CountedEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append(limit.time)
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    engine = CountedEngine({"c3c5": 0, "c3d3": 10, "c3b3": -200, "c3e3": -220})
    event = Event(False, capture_square=chess.C5 if announced else None)
    belief = replace(_last_major_view(piece), events=(event,), seconds_left=clock)
    config = StockfishConfig(multipv=2, random_seed=52)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: engine)
    assert order[0] == expected
    if expected == "c3d3":
        assert order[1] == "c3c5"
    assert sorted(order) == sorted(belief.legal_actions)
    assert calls == pytest.approx([0.035] * 4 if clock >= 10 else [0.05] * 2)


@pytest.mark.parametrize(
    "scores,expected",
    [
        ([20, -100, None, None], "c3d3"),
        ([20, None, None, None], "c3c5"),
        ([20, 10, 5, -101], "c3c5"),
        ([-20, -50, -40, -10], "c3c5"),
    ],
)
def test_guard_requires_reported_close_scores_and_respects_unanimous_captures(scores, expected):
    from stockfish_bot.policy import _guard_last_major

    plan = ("c3c5", "c3d3")
    take, guard = map(chess.Move.from_uci, plan)
    lines = []
    for best, score in zip((150, -900, 300, -250), scores):
        row = {take: best}
        if score is not None:
            row[guard] = best + score
        lines.append(row)
    order = _guard_last_major(_last_major_view().positions, plan, lines, dict.fromkeys(plan, 0))
    assert order[0] == expected


@pytest.mark.parametrize("risk", ["attack", "piece", "runner", "refused", "mate", "no majority", "same line"])
def test_guard_keeps_tactics_and_checks_positions_outside_the_engine_sample(risk):
    from stockfish_bot.policy import _guard_last_major

    positions = list(_last_major_view().positions)
    board = chess.Board(positions[-1])
    plan = ("c3c5", "c3c2" if risk == "same line" else "c3d3")
    take, guard = map(chess.Move.from_uci, plan)
    lines = [{take: 0, guard: 30} for _ in range(4)]
    bonuses = dict.fromkeys(plan, 0)
    if risk == "attack":
        board.set_piece_at(chess.E5, chess.Piece(chess.KNIGHT, chess.BLACK))
    if risk == "piece":
        board.set_piece_at(chess.C5, chess.Piece(chess.BISHOP, chess.BLACK))
    if risk == "runner":
        board.set_piece_at(chess.A2, chess.Piece(chess.PAWN, chess.BLACK))
    if risk == "refused":
        bonuses[guard.uci()] = -75
    if risk == "mate":
        lines[0][take] = 99997
    if risk == "no majority":
        for i in range(4):
            other = chess.Board(positions[i])
            other.remove_piece_at(chess.C5)
            positions[i] = other.fen()
    assert board.is_valid() and not board.is_check()
    positions[-1] = board.fen()
    assert _guard_last_major(positions, plan, lines, bonuses) == plan


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("piece", ["Q", "R"])
def test_stockfish_supports_guarded_move_when_a_king_can_retake(piece):
    from stockfish_bot.policy import _guard_last_major, _sample_scores

    plan = ("c3c5", "c3d3")
    roots = list(map(chess.Move.from_uci, plan))
    positions = []
    lines = []
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        for king in (chess.B5, chess.D5):
            board = chess.Board(f"8/p7/8/2p4p/8/2{piece}5/3K4/8 w - - 0 1")
            board.set_piece_at(king, chess.Piece(chess.KING, chess.BLACK))
            assert board.is_valid() and all(board.is_legal(m) for m in roots)
            positions.append(board.fen())
            lines.append(
                _sample_scores(
                    board=board, root_moves=roots, engine=engine, limit=chess.engine.Limit(depth=6), multipv=2
                )
            )
    assert _guard_last_major(positions, plan, lines, dict.fromkeys(plan, 0)) == ("c3d3", "c3c5")


# In the first three positions Kd4 fails. The queen is really on g1
# in only one of them. In the other two it can take our major on g1.
_EXCHANGE_BOARDS = (
    "8/8/7k/8/8/2K5/8/1Q4q1 w - - 0 1",
    "8/8/7k/8/6q1/2K5/8/1Q6 w - - 0 1",
    "8/8/8/7k/6q1/2K5/8/1Q6 w - - 0 1",
    "8/8/7k/6q1/8/2K5/8/1Q6 w - - 0 1",
)
_EXCHANGE_PLAN = ("c3d4", "b1g1", "b1b2", "b1d1", "c3d2")


@pytest.mark.parametrize(
    "clock,capture,guard",
    [(10, False, True), (5, False, False), (10, True, False)],
)
def test_guard_a_major_retry_after_a_king_refusal(monkeypatch, clock, capture, guard):
    from stockfish_bot.belief import Event

    # Isolate the final safety pass. The last board accepts the king step
    # and its strong objection to Qb2 must not count after a refusal.
    monkeypatch.setattr("stockfish_bot.policy._attempt_plan", lambda *args, **kwargs: _EXCHANGE_PLAN)
    calls = []

    class ExchangeEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append(limit.time)
            self.scores = {"b1b2": 30, "b1g1": 0, "b1d1": -100, "c3d2": -150}
            if board.piece_at(chess.G5):
                self.scores.update({"c3d4": 900, "b1b2": -500})
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/2K5/8/1Q6 w - - 0 1",
        legal_actions=_EXCHANGE_PLAN,
        positions=_EXCHANGE_BOARDS,
        events=(Event(False, capture_square=chess.G4 if capture else None),),
        seconds_left=clock,
        material_summary={"black": {"pieces_remaining": 2, "pawns_captured": 8}},
    )
    config = StockfishConfig(multipv=2, random_seed=7)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: ExchangeEngine({}))
    expected = ("c3d4", "b1b2", "b1g1", "b1d1", "c3d2") if guard else _EXCHANGE_PLAN
    assert order == expected
    assert calls == pytest.approx([0.035] * 4 if clock >= 10 else [0.05] * 2)


@pytest.mark.parametrize(
    "case",
    ["one score", "duplicate", "large gap", "mate", "forced loss", "unanimous", "tie", "no prize", "history", "unsafe"],
)
def test_retain_last_major_plan_without_both_danger_and_engine_support(case):
    from stockfish_bot.policy import _guard_major_exchange

    king, raid, guard, *_ = map(chess.Move.from_uci, _EXCHANGE_PLAN)
    boards = list(map(chess.Board, _EXCHANGE_BOARDS))
    scores = [{raid: 900}, {guard: 0, raid: -500}, {guard: -5, raid: -400}, {guard: 100}]
    bonuses = dict.fromkeys(_EXCHANGE_PLAN, 0)
    if case == "one score":
        del scores[2][guard]
    if case == "duplicate":
        boards[2] = boards[1].copy()
        boards[2].halfmove_clock += 1
    if case == "large gap":
        scores[2] = {raid: 110, guard: 9}
    if case == "mate":
        scores[0][raid] = 99997
    if case == "forced loss":
        scores[2] = {raid: -99998, guard: -99997}
    if case == "unanimous":
        scores[1][raid] = scores[2][raid] = 10
    if case == "history":
        bonuses[guard.uci()] = -100
    reviews = [(i, q, scores[i]) for i, q in enumerate(boards)]
    if case == "tie":
        boards.pop(2)
        reviews.pop(2)
    if case == "no prize":
        boards.pop(0)
        reviews.pop(0)
    assert boards[-1].is_legal(king)
    if case == "unsafe":
        # A board outside the engine sample allows ...Rxb2. Even after
        # Kxb2, giving a queen for a rook fails the material test.
        boards.extend(
            [
                chess.Board("8/8/8/8/6qk/2K5/8/1Q6 w - - 0 1"),
                chess.Board("8/8/7k/8/1r6/2K5/8/1Q6 w - - 0 1"),
            ]
        )
        assert all(q.is_valid() and not q.is_legal(king) for q in boards[-2:])
    result = _guard_major_exchange([q.fen() for q in boards], _EXCHANGE_PLAN, reviews, bonuses)
    assert result == _EXCHANGE_PLAN


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("piece", ["R", "Q"])
@pytest.mark.parametrize("white", [True, False])
def test_stockfish_supports_a_guarded_retreat_against_a_final_queen(piece, white):
    from stockfish_bot.policy import _guard_major_exchange, _sample_scores

    boards = [chess.Board(fen.replace("Q", piece)) for fen in _EXCHANGE_BOARDS]
    if not white:
        boards = [board.mirror() for board in boards]
    plan = ("c3d4", "b1g1", "b1b2") if white else ("c6d5", "b8g8", "b8b7")
    roots = list(map(chess.Move.from_uci, plan[1:]))
    reviews = []
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        for i, board in enumerate(boards[1:3], start=1):
            lines = _sample_scores(
                board=board, root_moves=roots, engine=engine, limit=chess.engine.Limit(depth=6), multipv=2
            )
            reviews.append((i, board, lines))
    result = _guard_major_exchange([q.fen() for q in boards], plan, reviews, dict.fromkeys(plan, 0))
    assert result == (plan[0], plan[2], plan[1])


# Qg7 mates on two different boards. A hidden rook can instead block
# the path from e7, in which case the next attempt must stay available.
_SLIDER_MATES = (_MATE_A.replace("2Q2", "1Q3"), _MATE_B.replace("2Q2", "1Q3"))
_BLOCKED_MATE = "7k/ppp1Qr2/7B/8/8/1K6/8/8 w - - 0 1"


@pytest.mark.parametrize(
    "other,require_all,expected",
    [
        ((_BLOCKED_MATE,), False, 2),
        ((_BLOCKED_MATE,), True, 0),
        ((_BLOCKED_MATE, _BLOCKED_MATE.replace("ppp1", "1pp1")), False, 0),
        ((_BLOCKED_MATE.replace("/8/1K6/", "/3n4/1K6/"),), False, 0),
    ],
)
def test_hidden_blocker_counts_against_mate_majority(other, require_all, expected):
    from stockfish_bot.policy import _mate_support

    positions = (*_SLIDER_MATES, *other)
    assert all(chess.Board(fen).is_valid() for fen in positions)
    move = chess.Move.from_uci("e7g7")
    assert _mate_support(move, positions, require_all=require_all, opening_ply=0) == expected


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("white", [True, False])
def test_stockfish_mate_probe_preserves_the_blocked_boards_reply(white):
    boards = [chess.Board(fen) for fen in (*_SLIDER_MATES, _BLOCKED_MATE)]
    visible = chess.Board("8/4Q3/7B/8/8/1K6/8/8 w - - 0 1")
    if not white:
        boards = [board.mirror() for board in boards]
        visible = visible.mirror()
    mate, quiet = ("e7g7", "e7e5") if white else ("e2g2", "e2e4")
    for board in boards:
        board.fullmove_number = 6
    belief = BeliefState(
        color=white,
        ply=boards[0].ply() + 1,
        visible_fen=visible.fen(),
        legal_actions=(quiet, mate),
        positions=tuple(board.fen() for board in boards),
        ruleset="cincinnati",
    )
    assert not boards[-1].is_legal(chess.Move.from_uci(mate))
    assert boards[-1].is_legal(chess.Move.from_uci(quiet))
    config = StockfishConfig(stockfish_path="stockfish", time_limit_seconds=0, depth=4)
    assert ranked_actions(belief, config=config) == (mate, quiet)


@pytest.mark.parametrize("opening_ply", [None, 12])
def test_a_blocker_still_vetoes_mate_outside_an_intact_opening(opening_ply):
    from stockfish_bot.policy import _mate_support

    positions = (*_SLIDER_MATES, _BLOCKED_MATE)
    move = chess.Move.from_uci("e7g7")
    assert not _mate_support(move, positions, require_all=False, opening_ply=opening_ply)


def _blocked_slide(piece="Q", blocker="b5", king="g8"):
    board = chess.Board(f"8/8/8/8/8/8/1{piece}6/7K w - - 0 1")
    board.set_piece_at(chess.parse_square(king), chess.Piece(chess.KING, chess.BLACK))
    board.set_piece_at(chess.parse_square(blocker), chess.Piece(chess.KNIGHT, chess.BLACK))
    assert board.is_valid() and not board.is_check()
    return board


_SLIDE_PLAN = ("b2b7", "b2b3", "b2b4", "b2b5", "b2e2")


@pytest.mark.parametrize("piece", ["Q", "R"])
def test_last_blocker_review_tries_the_farthest_safe_capture_first(piece):
    from stockfish_bot.policy import _last_blocker_retry

    boards = [_blocked_slide(piece, square) for square in ("b4", "d7", "b5")]
    plan = _SLIDE_PLAN

    class Compare(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            assert board.fen() == boards[-1].fen()
            assert {move.uci() for move in root_moves} == {"b2b3", "b2b5"}
            assert multipv == 2 and limit.time == 0.015
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    engine = Compare({"b2b5": 500, "b2b3": 100})
    order = _last_blocker_retry(engine, chess.engine.Limit(time=0.015), [b.fen() for b in boards], plan)
    assert order == ("b2b7", "b2b5", "b2b3", "b2b4", "b2e2")
    # A nearer blocker still reaches the original retry after two refusals.
    assert [next(u for u in order if b.is_legal(chess.Move.from_uci(u))) for b in boards] == ["b2b3", "b2b7", "b2b5"]


@pytest.mark.parametrize("score,prior", [(499, 100), (0, -800), (-50, -750)])
def test_last_blocker_needs_a_winning_score_and_a_clear_engine_preference(score, prior):
    from stockfish_bot.policy import _last_blocker_retry

    engine = FakeEngine({"b2b5": score, "b2b3": prior})
    assert _last_blocker_retry(engine, chess.engine.Limit(depth=4), [_blocked_slide().fen()], _SLIDE_PLAN) == _SLIDE_PLAN


def test_last_blocker_needs_both_uci_scores():
    from stockfish_bot.policy import _last_blocker_retry

    class Incomplete(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            return super().analyse(board, limit, root_moves=root_moves, multipv=1)

    engine = Incomplete({"b2b5": 900})
    assert _last_blocker_retry(engine, chess.engine.Limit(depth=4), [_blocked_slide().fen()], _SLIDE_PLAN) == _SLIDE_PLAN


@pytest.mark.parametrize("blocker", ["b5", "b4", "d7"])
def test_last_blocker_keeps_all_possible_enemy_king_defenders(blocker):
    from stockfish_bot.policy import _last_blocker_retry

    # Even when b2b7 succeeds in this position, its king location can
    # still be right. Pairing that king with the blocker would lose the rook.
    defended = _blocked_slide("R", blocker, "c5")
    positions = (_blocked_slide("R").fen(), defended.fen())
    assert _last_blocker_retry(None, chess.engine.Limit(depth=4), positions, _SLIDE_PLAN) == _SLIDE_PLAN


def test_last_blocker_rejects_a_capture_that_stalemates():
    from stockfish_bot.policy import _last_blocker_retry

    board = chess.Board("k7/8/1nK5/8/8/8/1Q6/8 w - - 0 1")
    assert board.is_valid()
    plan = ("b2b7", "b2b3", "b2b6")
    assert _last_blocker_retry(None, chess.engine.Limit(depth=4), [board.fen()], plan) == plan
    board.push_uci("b2b6")
    assert board.is_stalemate()


@pytest.mark.parametrize(
    "clock,samples,enemy_count,announced,review",
    [
        (10, 4, 2, False, True),
        (5, 4, 2, False, False),
        (10, 2, 2, False, False),
        (10, 4, 3, False, False),
        (10, 4, 2, True, False),
    ],
)
def test_last_blocker_review_uses_only_a_reserved_search(monkeypatch, clock, samples, enemy_count, announced, review):
    from stockfish_bot.evidence import Event

    calls = []

    class CountedEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append(limit.time)
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/1Q6/7K w - - 0 1",
        legal_actions=_SLIDE_PLAN,
        positions=tuple(_blocked_slide(blocker=sq).fen() for sq in ("b5", "d7", "e7", "f7")),
        seconds_left=clock,
        material_summary={"black": {"pieces_remaining": enemy_count}},
        events=(Event(False, capture_square=chess.A2 if announced else None),),
    )
    # Hold the first pass constant and observe the budget left for its retry.
    monkeypatch.setattr("stockfish_bot.policy._attempt_plan", lambda *args, **kwargs: _SLIDE_PLAN)
    config = StockfishConfig(multipv=2, sample_count=samples, random_seed=21)
    engine = CountedEngine({"b2b7": 1200, "b2b3": 300, "b2b5": 800})
    order = ranked_actions(belief, config=config, engine_factory=lambda _: engine)
    assert order[0] == "b2b7" and order[1] == ("b2b5" if review else "b2b3")
    expected = [0.05] * 2 if clock < 10 else [0.035] * samples
    assert calls == pytest.approx(expected + ([0.015] if review else []))


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("white", [True, False])
def test_stockfish_prefers_taking_the_last_rook_to_stopping_in_its_path(white):
    from stockfish_bot.policy import _last_blocker_retry

    board = _blocked_slide("R")
    board.set_piece_at(chess.B5, chess.Piece(chess.ROOK, chess.BLACK))
    if not white:
        board = board.mirror()
    plan = ("b2b7", "b2b3", "b2b5") if white else ("b7b2", "b7b6", "b7b4")
    assert not board.is_legal(chess.Move.from_uci(plan[0]))
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        order = _last_blocker_retry(engine, chess.engine.Limit(depth=6), [board.fen()], plan)
    assert order == (plan[0], plan[2], plan[1])


def _last_pawn_boards():
    boards = []
    for king in (chess.B2, chess.B3, chess.B4, chess.B5):
        board = chess.Board("8/5n1P/5K2/8/3p4/2p5/8/8 w - - 0 1")
        board.set_piece_at(king, chess.Piece(chess.KING, chess.BLACK))
        assert board.is_valid() and not board.is_check()
        boards.append(board)
    return boards


@pytest.mark.parametrize(
    "clock,previous,announced,first",
    [
        (10, "h6h7", False, "f6f7"),
        (9, "h6h7", False, "h7h8q"),
        (10, "e5f6", False, "h7h8q"),
        (10, "h6h7", True, "h7h8q"),
    ],
)
def test_last_pawn_uses_one_king_tempo_only_after_a_quiet_advance(clock, previous, announced, first):
    from stockfish_bot.evidence import Event

    boards = _last_pawn_boards()
    for board in boards[2:]:
        board.remove_piece_at(chess.F7)
        board.set_piece_at(chess.F5, chess.Piece(chess.KNIGHT, chess.BLACK))
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/7P/5K2/8/8/8/8/8 w - - 0 1",
        legal_actions=("h7h8q", "f6f7", "h7h8n"),
        positions=tuple(board.fen() for board in boards),
        events=(Event(True, previous), Event(False, pawn_tries=int(announced))),
        seconds_left=clock,
    )
    calls = []

    class CountedEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append(limit.time)
            self.scores["h7h8q"] = -550 if board.king(chess.BLACK) == chess.B2 else -150
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    engine = CountedEngine({"f6f7": 0, "h7h8n": -600})
    order = ranked_actions(belief, config=StockfishConfig(random_seed=42), engine_factory=lambda _: engine)
    assert order[0] == first
    if first == "f6f7":
        assert order[1] == "h7h8q"
    assert sorted(order) == sorted(belief.legal_actions)
    assert calls == pytest.approx([0.05] * (4 if clock >= 10 else 2))


@pytest.mark.parametrize(
    "pairs",
    [
        [(-600, 0), (None, 10), (-400, None)],  # Only one paired comparison.
        [(-600, 0), (-400, 30), (0, None)],  # A drawing promotion is plausible.
        [(-600, 0), (-400, 30), (-500, -99996)],  # A forced loss after the king move.
        [(-500, -400), (-350, -250)],  # No more than one pawn of benefit.
        [(-5000, 0), (-300, -250), (-300, -800)],  # One clear line against the king move.
        [(-450, 0), (-400, 0)],  # No rook-sized swing.
    ],
)
def test_last_pawn_requires_paired_engine_support(pairs):
    from stockfish_bot.policy import _escort_last_pawn

    plan = ("h7h8q", "f6f7")
    lines = [
        {chess.Move.from_uci(uci): value for uci, value in zip(plan, pair) if value is not None} for pair in pairs
    ]
    boards = _last_pawn_boards()
    scores = dict(zip((b.board_fen() for b in boards), lines))
    assert _escort_last_pawn([b.fen() for b in boards], plan, scores) == plan


@pytest.mark.parametrize("guard", ["blocked", "safe", "rare", "pawn", "away", "wait", "capture", "underpromotion"])
def test_last_pawn_checks_the_entire_pool_and_preserves_other_promotions(guard):
    from stockfish_bot.policy import _escort_last_pawn

    boards = _last_pawn_boards()
    plan = ("h7h8q", "f6f7")
    if guard == "blocked":
        boards[-1].set_piece_at(chess.H8, chess.Piece(chess.ROOK, chess.BLACK))
    elif guard == "safe":
        for board in boards[1:]:
            board.remove_piece_at(chess.F7)
    elif guard == "rare":
        for board in boards[2:]:
            board.set_piece_at(chess.F8, chess.Piece(chess.ROOK, chess.BLACK))
    elif guard == "pawn":
        for board in boards:
            board.set_piece_at(chess.H4, chess.Piece(chess.ROOK, chess.BLACK))
    elif guard == "away":
        plan = ("h7h8q", "f6e5")
    elif guard == "wait":
        plan = ("h7h8q", "f6g6")
    elif guard == "capture":
        plan = ("h7g8q", "f6f7")
    else:
        plan = ("h7h8n", "f6f7")
    lines = {b.board_fen(): {chess.Move.from_uci(plan[0]): -600, chess.Move.from_uci(plan[1]): 0} for b in boards}
    assert _escort_last_pawn([board.fen() for board in boards], plan, lines) == plan


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("white", [True, False])
def test_stockfish_can_remove_a_knight_covering_the_promotion_square(white):
    from stockfish_bot.policy import _escort_last_pawn, _sample_scores

    plan = ("h7h8q", "f6f7") if white else ("h2h1q", "f3f2")
    boards = [board if white else board.mirror() for board in _last_pawn_boards()]
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        lines = [
            _sample_scores(
                board=board,
                root_moves=list(map(chess.Move.from_uci, plan)),
                engine=engine,
                limit=chess.engine.Limit(depth=6),
                multipv=2,
            )
            for board in boards
        ]
    scores = dict(zip((b.board_fen() for b in boards), lines))
    assert _escort_last_pawn([board.fen() for board in boards], plan, scores) == plan[::-1]


def test_king_support_cannot_come_only_from_boards_that_lose_the_queen():
    from stockfish_bot.policy import _escort_last_pawn

    boards = _last_pawn_boards()
    plan = ("h7h8q", "f6f7")
    push, step = map(chess.Move.from_uci, plan)
    for board in boards[2:]:
        board.remove_piece_at(chess.F7)
    scores = {board.board_fen(): {push: -800, step: -100} for board in boards[:2]}
    scores.update({board.board_fen(): {push: -250, step: -300} for board in boards[2:]})
    positions = [board.fen() for board in boards]
    assert _escort_last_pawn(positions, plan, scores) == plan
    scores[boards[-1].board_fen()][step] = -100
    assert _escort_last_pawn(positions, plan, scores) == plan[::-1]


def _uncertain_rook_slide():
    boards = []
    visible = chess.Board("8/8/8/8/8/8/8/R3K1N1 w - - 0 1")
    for blocker in (None, chess.A7, chess.A3, chess.A4, chess.A5):
        board = visible.copy()
        board.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
        queen = chess.A7 if blocker == chess.A7 else chess.A8
        board.set_piece_at(queen, chess.Piece(chess.QUEEN, chess.BLACK))
        pawn = chess.B7 if blocker in (None, chess.A7) else blocker
        board.set_piece_at(pawn, chess.Piece(chess.PAWN, chess.BLACK))
        assert board.is_valid()
        boards.append(board)
    return boards


@pytest.mark.parametrize(
    "clock,call,capture,margin,second",
    [
        (10, False, False, 100, "g1h3"),
        (10, False, False, 101, "a1a7"),
        (9, False, False, 100, "a1a7"),
        (10, True, False, 100, "a1a7"),
        (10, False, True, 100, "a1a7"),
    ],
)
def test_rare_rook_retry_keeps_the_first_slide_and_uses_one_spare_comparison(clock, call, capture, margin, second):
    from stockfish_bot.evidence import Event

    boards = _uncertain_rook_slide()
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/8/8/R3K1N1 w - - 0 1",
        legal_actions=("a1a8", "a1a7", "g1f3", "g1h3", "e1f1", "e1d1"),
        positions=tuple(board.fen() for board in boards),
        events=(Event(False, pawn_tries=int(call), capture_square=chess.B4 if capture else None),),
        seconds_left=clock,
    )
    calls = []

    class CountedEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append((board.fen(), [m.uci() for m in root_moves], limit.time))
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    engine = CountedEngine({"a1a8": 900, "a1a7": margin, "g1f3": -50, "g1h3": 0, "e1f1": -90, "e1d1": -100})
    order = ranked_actions(
        belief, config=StockfishConfig(multipv=3, random_seed=2), engine_factory=lambda _: engine
    )
    assert order[0:2] == ("a1a8", second)
    assert set(order[1:3]) == {"g1h3", "a1a7"}
    assert sorted(order) == sorted(belief.legal_actions)
    if clock >= 10 and not call and not capture:
        assert len(calls) == 5
        assert calls[-1] == (boards[1].fen(), ["a1a7", "g1h3"], pytest.approx(0.015))
    else:
        assert len(calls) == (2 if clock < 10 else 4)
    assert sum(t for _, _, t in calls) <= 0.2


@pytest.mark.parametrize(
    "reason",
    ["too_few", "two_captures", "small_piece", "missing", "remote", "refuted", "mate", "unsafe", "incomplete"],
)
def test_blocked_raid_requires_two_different_boards_and_complete_scores(reason):
    from stockfish_bot.policy import _review_blocked_raid

    boards = _uncertain_rook_slide()
    plan = ("a1a8", "a1a7", "g1h3")
    other = chess.Move.from_uci(plan[2])
    lines = {other: 100, chess.Move.from_uci("g1f3"): 200}
    index = 2
    if reason == "too_few":
        boards.pop()
    elif reason == "two_captures":
        boards[2].remove_piece_at(chess.A3)
        boards[2].remove_piece_at(chess.A8)
        boards[2].set_piece_at(chess.A7, chess.Piece(chess.ROOK, chess.BLACK))
    elif reason == "small_piece":
        boards[1].set_piece_at(chess.A7, chess.Piece(chess.BISHOP, chess.BLACK))
    elif reason == "missing":
        del lines[other]
    elif reason == "remote":
        lines[other] = -1
    elif reason == "refuted":
        index = 0  # The first slide worked here.
    outcomes = [{u: (0, None) for u in plan if board.is_legal(chess.Move.from_uci(u))} for board in boards]
    reviews = [(index, boards[index], lines)]
    engine = None  # All other guards should return before requesting another search.
    if reason == "mate":
        engine = FakeEngine({"a1a7": 99998, "g1h3": 99997})
    elif reason == "unsafe":
        engine = FakeEngine({"a1a7": -99995, "g1h3": -99994})
    elif reason == "incomplete":
        class Incomplete(FakeEngine):
            def analyse(self, board, limit, *, root_moves, multipv):
                return super().analyse(board, limit, root_moves=root_moves, multipv=1)

        engine = Incomplete({})
    assert _review_blocked_raid(engine, chess.engine.Limit(depth=6), plan, boards, reviews, outcomes) == plan


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("white", [True, False])
def test_stockfish_compares_the_alternative_on_the_only_board_with_a_rook_capture(white):
    from stockfish_bot.policy import _review_blocked_raid, _sample_scores

    plan = ("a1a8", "a1a7", "d3e4") if white else ("a8a1", "a8a2", "d6e5")
    boards = []
    for blocker in (None, chess.A3, chess.A4, chess.A5):
        board = chess.Board("7k/r1p5/8/8/4q3/3B4/8/R5K1 w - - 0 1")
        if blocker is not None:
            board.set_piece_at(blocker, chess.Piece(chess.PAWN, chess.BLACK))
        assert board.is_valid()
        boards.append(board if white else board.mirror())
    outcomes = [{u: (0, None) for u in plan if board.is_legal(chess.Move.from_uci(u))} for board in boards]
    limit = chess.engine.Limit(depth=6)
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        lines = _sample_scores(
            board=boards[1], root_moves=list(boards[1].legal_moves), engine=engine, limit=limit, multipv=3
        )
        order = _review_blocked_raid(engine, limit, plan, boards, [(1, boards[1], lines)], outcomes)
    assert order == (plan[0], plan[2], plan[1])


def _rook_raid_boards():
    # One loose knight, two empty landings defended by a rook, one blocked file.
    return [
        chess.Board(f"{top}/8/2q5/3B4/5PPP/R5K1 w - - 0 1")
        for top in ("n7/5pkp/7r", "2r5/5pkp/7n", "3r4/5pkp/7n")
    ] + [chess.Board("2r5/5pkp/8/n7/2q5/3B4/5PPP/R5K1 w - - 0 1")]


def _raid_result(boards, plan, scored):
    from stockfish_bot.policy import _guard_rook_raid

    before = [board.fen() for board in boards]
    assert all(board.is_valid() for board in boards)
    reviews = [(i, boards[i], lines) for i, lines in scored.items()]
    outcomes = [{u: (0, None) for u in plan if board.is_legal(chess.Move.from_uci(u))} for board in boards]
    order = _guard_rook_raid(before, plan, reviews, outcomes)
    assert [board.fen() for board in boards] == before
    return order


@pytest.mark.parametrize("white", [True, False])
@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
def test_uci_alternative_covers_the_rook_raid_after_a_refused_pawn_probe(white):
    from stockfish_bot.policy import _sample_scores

    boards = [q if white else q.mirror() for q in _rook_raid_boards()]
    plan = ("f2e3", "a1a8", "d3c4") if white else ("f7e6", "a8a1", "d6c5")
    raid, other = map(chess.Move.from_uci, plan[1:])
    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        lines = _sample_scores(
            board=boards[0], root_moves=[raid, other], engine=engine, limit=chess.engine.Limit(depth=6), multipv=2
        )
    assert lines[other] > lines[raid]
    assert _raid_result(boards, plan, {0: lines, 3: {other: 0}}) == (plan[0], plan[2], plan[1])


@pytest.mark.parametrize(
    "reason",
    [
        "duplicate", "earlier_success", "major", "missing", "expensive", "mate", "losing",
        "no_capture", "quiet_worse", "incomplete", "hanging", "terminal", "ahead",
    ],
)
def test_rook_raid_needs_real_agreement_and_distinct_surviving_dangers(reason):
    boards = _rook_raid_boards()
    plan = ("f2e3", "a1a8", "d3c4")
    raid, other = map(chess.Move.from_uci, plan[1:])
    lines = {raid: 400, other: 80}
    scores = {0: lines, 3: {other: 50}}
    if reason == "duplicate":
        boards[2] = boards[1].copy()
        boards[2].halfmove_clock = 9
    elif reason == "earlier_success":
        boards[2].set_piece_at(chess.E3, chess.Piece(chess.PAWN, chess.BLACK))
    elif reason == "major":
        boards[0].set_piece_at(chess.A8, chess.Piece(chess.QUEEN, chess.BLACK))
    elif reason == "missing":
        del lines[raid]
    elif reason == "expensive":
        lines[other] -= 1
    elif reason == "mate":
        lines.update({raid: 99997, other: 99992})
    elif reason == "losing":
        lines.update({raid: -99998, other: -99997})
    elif reason == "no_capture":
        boards[0].remove_piece_at(chess.A8)
        lines[other] = 500
    elif reason == "quiet_worse":
        scores[1] = {raid: -50, other: -51}
    elif reason == "incomplete":
        scores[1] = {raid: -50}
    elif reason == "hanging":
        boards[3].remove_piece_at(chess.C4)
    elif reason == "terminal":
        boards.append(chess.Board("7k/6pp/8/8/8/3B4/5PPP/R5K1 w - - 0 1"))
    else:
        for square in (chess.C6, chess.D6, chess.E6):
            extra = boards[0].copy()
            extra.set_piece_at(square, extra.remove_piece_at(chess.H6))
            boards.append(extra)
    assert _raid_result(boards, plan, scores) == plan


def test_rook_alternative_must_cover_every_route_and_match_a_quiet_score():
    boards = _rook_raid_boards()
    plan = ("a1a8", "d3c4", "g2g3")
    raid, other, pawn = map(chess.Move.from_uci, plan)
    scores = {0: {raid: 375, other: 55, pawn: 85}, 1: {raid: -150, other: -150, pawn: -125}}
    boards[2].set_piece_at(chess.G3, chess.Piece(chess.PAWN, chess.BLACK))
    assert _raid_result(boards, plan, scores) == ("d3c4", "a1a8", "g2g3")


@pytest.mark.parametrize("clock, call, capture", [(10, False, False), (12, False, True), (12, True, False), (5, False, False)])
def test_rook_guard_uses_the_full_pool_without_new_searches(clock, call, capture, monkeypatch):
    from stockfish_bot.evidence import Event

    boards = _rook_raid_boards()[:3]
    for knight in (chess.A3, chess.A4, chess.A5, chess.A6, chess.A7):
        for rook in (chess.C8, chess.D8, chess.E8):
            board = boards[1].copy()
            board.set_piece_at(knight, board.remove_piece_at(chess.H6))
            board.set_piece_at(rook, board.remove_piece_at(chess.C8))
            boards.append(board)
    # The engine sees a free knight and three blocked files. Both
    # dangerous placements lie outside the sixteen-board tactical sample.
    seed = 1026
    sample = random.Random(seed).sample(range(len(boards)), 16)
    assert sample[0] == 0 and set(sample).isdisjoint({1, 2})
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/3B4/5PPP/R5K1 w - - 0 1",
        legal_actions=("a1a8", "g2g3", "d3c4", "f2f4", "f2f3", "d3b5"),
        positions=tuple(board.fen() for board in boards),
        events=(Event(False, pawn_tries=int(call), capture_square=chess.C4 if capture else None),),
        seconds_left=clock,
    )
    calls = []

    class CountedEngine(FakeEngine):
        def analyse(self, board, limit, *, root_moves, multipv):
            calls.append(limit.time)
            return super().analyse(board, limit, root_moves=root_moves, multipv=multipv)

    engine = CountedEngine({"a1a8": 300, "g2g3": 200, "d3c4": -500, "f2f4": 100})
    order = ranked_actions(
        belief, config=StockfishConfig(multipv=3, random_seed=seed), engine_factory=lambda _: engine
    )
    assert sorted(order) == sorted(belief.legal_actions)
    if clock < 10:
        assert len(calls) == 2
        assert order[0] == "d3c4"
    elif call or capture:
        assert order[0] == "a1a8"
    else:
        assert order[:2] == ("g2g3", "a1a8")
        assert sum(calls) == pytest.approx(0.2)

    before = calls.copy()
    calls.clear()
    monkeypatch.setattr("stockfish_bot.policy._guard_rook_raid", lambda positions, plan, *_: plan)
    original = ranked_actions(
        belief, config=StockfishConfig(multipv=3, random_seed=seed), engine_factory=lambda _: engine
    )
    assert calls == before
    if clock < 10 or call or capture:
        assert order == original
    else:
        assert original[:2] == ("a1a8", "g2g3")


@pytest.mark.parametrize(
    "placement, actions, expected",
    [
        ("8/8/8/8/8/8/3Q4/3K4", ("d2e3", "d2c3", "d2d8", "d1e1"), ("d2e3", "d2d8", "d1e1", "d2c3")),
        ("8/8/8/8/8/8/8/2K1R3", ("e1e2", "e1e8", "e1d1", "e1h1"), ("e1e2", "e1d1", "e1h1", "e1e8")),
        ("8/8/8/8/8/8/3B4/2K5", ("d2e1", "d2a5", "d2h6", "c1b2"), ("d2e1", "d2h6", "c1b2", "d2a5")),
        ("8/8/8/8/8/8/3N4/4K3", ("d2b1", "d2e4", "e1f1", "d2b3"), ("d2b1", "e1f1", "d2e4", "d2b3")),
    ],
)
def test_unobstructable_refusal_leaves_only_retries_on_the_pin_line(placement, actions, expected):
    from stockfish_bot.evidence import Event
    from stockfish_bot.policy import _defer_pinned_retries

    belief = BeliefState(chess.WHITE, placement + " w - - 0 1", actions, events=(Event(False),))
    assert _defer_pinned_retries(belief, actions) == expected


@pytest.mark.parametrize("ruleset", ["wild16", "berkeley", "cincinnati"])
@pytest.mark.parametrize("clock", [2, 5, 1200])
def test_recorded_pin_restricts_fallback_only_for_the_same_turn(ruleset, clock):
    from dataclasses import replace

    from stockfish_bot.evidence import Event
    from stockfish_bot.policy import _defer_pinned_retries

    actions = ("d2e2", "d2d4", "d2f4", "d1e1")
    refused = Event(True, "d2e3", move_done=False)
    belief = BeliefState(
        chess.WHITE, "8/8/8/8/8/8/3Q4/3K4 w - - 0 1", actions,
        ruleset=ruleset, events=(Event(False), refused), positions=(), seconds_left=clock,
    )
    assert _defer_pinned_retries(belief, actions) == ("d2d4", "d1e1", "d2e2", "d2f4")
    assert set(ranked_actions(belief)[:2]) == {"d2d4", "d1e1"}
    later = replace(belief, events=(refused, Event(True, "d2d3"), Event(False)))
    assert _defer_pinned_retries(later, actions)[0] == "d2e2"


@pytest.mark.parametrize(
    "reason",
    ["check", "no_history", "own_move", "slider", "blocked", "occupied", "pawn", "king", "unrelated", "invalid"],
)
def test_ambiguous_or_obstructed_refusal_cannot_establish_a_pin(reason):
    from stockfish_bot.evidence import Event
    from stockfish_bot.policy import _defer_pinned_retries

    board = chess.Board("8/8/8/8/8/3Q4/8/3K4 w - - 0 1")
    events = (Event(False),)
    refusal, retry = "d3e3", "d3c3"
    if reason == "check":
        events = (Event(False, checks=("CHECK_RANK",)),)
    elif reason == "no_history":
        events = ()
    elif reason == "own_move":
        events = (Event(True, "e4d3"),)
    elif reason == "slider":
        refusal = "d3g3"
    elif reason == "blocked":
        board.set_piece_at(chess.D2, chess.Piece(chess.PAWN, chess.WHITE))
    elif reason == "occupied":
        board.set_piece_at(chess.E3, chess.Piece(chess.PAWN, chess.WHITE))
    elif reason == "pawn":
        board.set_piece_at(chess.D3, chess.Piece(chess.PAWN, chess.WHITE))
        refusal, retry = "d3e4", "d3c4"
    elif reason == "king":
        refusal, retry = "d1e1", "d1c1"
    elif reason == "unrelated":
        board.set_piece_at(chess.C3, board.remove_piece_at(chess.D3))
        refusal, retry = "c3d3", "c3b3"
    else:
        refusal = "d3e5"
    order = (refusal, retry, "d1c2")
    belief = BeliefState(chess.WHITE, board.fen(), order, events=events)
    assert _defer_pinned_retries(belief, order) == order


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
@pytest.mark.parametrize("white", [True, False])
def test_stockfish_keeps_the_capture_but_avoids_futile_retries_after_a_hidden_pin(white):
    from stockfish_bot.evidence import Event

    # Stockfish sees a plausible free queen. Another compatible position
    # has that queen behind our own, pinning it to our king.
    sample = chess.Board("k7/8/8/8/8/4q3/3Q4/3K4 w - - 0 1")
    pinned = chess.Board("k2q4/8/8/8/8/8/3Q4/3K4 w - - 0 1")
    visible = chess.Board("8/8/8/8/8/8/3Q4/3K4 w - - 0 1")
    order = ("d2e3", "d2c3", "d2d3", "d2e2", "d2d4", "d2c2", "d1c1")
    if not white:
        sample, pinned, visible = (board.mirror() for board in (sample, pinned, visible))
        order = ("d7e6", "d7c6", "d7d6", "d7e7", "d7d5", "d7c7", "d8c8")
    belief = BeliefState(white, visible.fen(), order, positions=(sample.fen(),), events=(Event(False),))
    config = StockfishConfig(stockfish_path="stockfish", time_limit_seconds=0, random_seed=20)
    ranked = ranked_actions(belief, config=config)
    assert sorted(ranked) == sorted(order)
    assert ranked[0] == order[0]
    assert not pinned.is_legal(chess.Move.from_uci(ranked[0]))
    assert pinned.is_legal(chess.Move.from_uci(ranked[1]))
    assert set(ranked[1:4]) == {order[2], order[4], order[6]}


def _recapture_pool():
    return tuple(f"4k3/7p/8/8/3{piece}4/3Q4/8/2K4R w - - 0 1" for piece in "nbrq")


@pytest.mark.parametrize(
    "ruleset,announcement,seconds,checks,pawn_call,expected",
    [
        ("wild16", "PIECE", 10, (), False, "d3d4"),
        ("cincinnati", "PIECE", 1200, (), False, "d3d4"),
        ("berkeley", None, 1200, (), False, "d3d2"),
        ("cincinnati", "PAWN", 1200, (), False, "d3d2"),
        ("cincinnati", "PIECE", 5, (), False, "d3d2"),
        ("cincinnati", "PIECE", 1200, ("CHECK_FILE",), False, "d3d2"),
        ("cincinnati", "PIECE", 1200, (), True, "d3d2"),
    ],
)
def test_queen_recapture_uses_the_announced_loss_and_existing_uci_lines(
    ruleset, announcement, seconds, checks, pawn_call, expected
):
    from stockfish_bot.evidence import Event

    last = Event(False, checks=checks, capture_square=chess.D4, captured_kind=announcement, has_pawn_capture=pawn_call)
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/3Q4/8/2K4R w - - 0 1",
        legal_actions=("d3d2", "d3d4", "h1h2"),
        positions=_recapture_pool(),
        events=(last,),
        ruleset=ruleset,
        seconds_left=seconds,
    )
    engine = FakeEngine({"d3d4": 150, "d3d2": 120, "h1h2": 40})
    config = StockfishConfig(sample_count=4, multipv=2, random_seed=8)
    order = ranked_actions(belief, config=config, engine_factory=lambda _: engine)
    assert order[0] == expected
    assert sorted(order) == sorted(belief.legal_actions)
    assert engine.closed


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize(
    "gaps,eligible",
    [
        ((0, 0, 0, 100), True),
        ((0, 0, 0, 101), False),
        ((0, 0, 1, 1), False),
        ((0, 0, 0, None), False),
    ],
)
def test_queen_recapture_needs_a_majority_without_a_clear_uci_objection(mirror, gaps, eligible):
    from stockfish_bot.policy import _clear_queen_recapture

    boards = [chess.Board(fen) for fen in _recapture_pool()]
    if mirror:
        boards = [board.mirror() for board in boards]
    capture = chess.Move.from_uci("d6d5" if mirror else "d3d4")
    other = chess.Move.from_uci("d6d7" if mirror else "d3d2")
    reviews = []
    for i, (board, gap) in enumerate(zip(boards, gaps)):
        scores = {other: 100}
        if gap is not None:
            scores[capture] = 100 - gap
        reviews.append((i, board, scores))
    assert _clear_queen_recapture(capture, [board.fen() for board in boards], reviews) is eligible


@pytest.mark.parametrize(
    "extra",
    [
        "4k3/7p/5b2/8/3n4/3Q4/8/2K4R w - - 0 1",  # A bishop can take the queen.
        "4k3/7p/8/8/3p4/3Q4/8/2K4R w - - 0 1",  # Only a pawn to take.
        "4k3/7p/8/8/8/3Q4/8/2K4R w - - 0 1",  # No piece to take.
        "4k3/7p/8/8/3n4/2rQ4/8/2K4R w - - 0 1",  # The capture leaves our king in check.
        "4k3/7p/8/8/3n4/1K1Q4/8/3r3R w - - 0 1",  # Moving the queen uncovers a rook.
    ],
)
def test_queen_recapture_checks_positions_outside_the_uci_sample(extra):
    from stockfish_bot.policy import _clear_queen_recapture

    move = chess.Move.from_uci("d3d4")
    pool = _recapture_pool()
    reviews = [(i, chess.Board(fen), {move: 100}) for i, fen in enumerate(pool)]
    assert _clear_queen_recapture(move, pool, reviews)
    assert not _clear_queen_recapture(move, (*pool, extra), reviews)


def test_queen_recapture_rejects_the_same_assumed_captor_or_a_forced_loss():
    from stockfish_bot.policy import _clear_queen_recapture

    move = chess.Move.from_uci("d3d4")
    pool = _recapture_pool()
    board = chess.Board(pool[0])
    first = (0, board, {move: 100})
    second = (1, chess.Board(pool[1]), {move: -99998})
    same_captor = (1, chess.Board("4k3/6p1/8/8/3n4/3Q4/8/2K4R w - - 0 1"), {move: 100})
    assert not _clear_queen_recapture(move, pool, [first, same_captor])
    assert not _clear_queen_recapture(move, pool, [first, second])


def test_queen_recapture_declines_a_possible_stalemate():
    from stockfish_bot.policy import _clear_queen_recapture

    move = chess.Move.from_uci("g5g6")
    boards = [chess.Board(f"7k/p7/6{piece}1/6Q1/3K4/8/8/8 w - - 0 1") for piece in "nb"]
    reviews = [(i, board, {move: 120}) for i, board in enumerate(boards)]
    positions = [board.fen() for board in boards]
    assert _clear_queen_recapture(move, positions, reviews)
    positions.append("7k/8/6n1/6Q1/3K4/8/8/8 w - - 0 1")
    assert not _clear_queen_recapture(move, positions, reviews)
