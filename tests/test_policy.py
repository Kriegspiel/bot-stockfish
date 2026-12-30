import random

import chess
import chess.engine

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
    from stockfish_bot.policy import _attempt_plan, _sample_scores

    board = chess.Board()
    engine = FakeEngine({"e2e4": -1200, "d2d4": -1300})
    moves = [chess.Move.from_uci(uci) for uci in engine.scores]
    scores = _sample_scores(
        board=board,
        root_moves=moves,
        engine=engine,
        limit=chess.engine.Limit(depth=1),
        multipv=1,
        missing_multipv_margin=50,
    )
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
