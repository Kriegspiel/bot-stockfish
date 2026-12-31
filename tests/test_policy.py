import random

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
    )
    assert outcomes == [{"e2e4": (100, -450), "d2d4": (0, 0)}]


def test_wild_pawn_threat_and_fast_promotion_fit_in_two_samples():
    from stockfish_bot.policy import _pawn_threats

    quiet = "6k1/8/8/8/4R3/8/8/6K1 w - - 0 1"
    danger = "6k1/8/8/3p4/4R3/8/8/6K1 w - - 0 1"
    runner = "6k1/8/8/8/4R3/7p/8/6K1 w - - 0 1"
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/4R3/8/8/6K1 w - - 0 1",
        positions=(quiet,) * 62 + (danger, runner),
        legal_actions=("e4e5", "g1h1"),
    )
    boards = sample_hypothesis_boards(belief, count=2, rng=random.Random(2), runner=chess.H3, screen_pawns=True)
    assert [b.fen() for b in boards] == [runner, danger]
    assert _pawn_threats(boards[1]) == chess.BB_E4
    assert _pawn_threats(boards[1].mirror()) == chess.BB_E5


def test_speculative_capture_without_an_engine_witness_needs_broader_support():
    from stockfish_bot.policy import _attempt_plan

    quiet = {"b1c3": (0, 0)}
    rare = {"b1c3": (0, None), "h1h8": (300, None)}
    assert _attempt_plan(("h1h8", "b1c3"), [quiet] * 7 + [rare], {}, 65)[0] == "b1c3"
    assert _attempt_plan(("h1h8", "b1c3"), [quiet] + [rare] * 7, {}, 65)[0] == "h1h8"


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
