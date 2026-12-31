"""Regression tests for the information available in each supported variant."""

from dataclasses import replace
from pathlib import Path

import chess
import pytest

from stockfish_bot.belief import (
    BeliefState,
    apply_move_result_evidence,
    restore_belief_snapshot,
    serialize_belief,
)
from stockfish_bot.endgame import rank_lone_king
from stockfish_bot.evidence import Event, read_events
from stockfish_bot.policy import fallback_ranked_actions
from stockfish_bot.positions import _matches_calls, pawn_tries, track_positions


@pytest.fixture
def referee(monkeypatch):
    pytest.importorskip("kriegspiel")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from arena import Referee

    return Referee


def test_binary_pawn_call_allows_two_routes_and_no_call_does_not_exclude_them(referee):
    game = referee("cincinnati")
    board = chess.Board()
    for uci in ("e2e4", "d7d5", "d2d4", "e7e5"):
        game.attempt(uci)
        board.push_uci(uci)
    state = game.state("cincy")
    del state["rule_variant"]
    belief = BeliefState.from_api_state(state, ruleset="cincinnati")
    last = belief.events[-1]
    assert last.pawn_tries is None and last.has_pawn_capture is True
    assert belief.events[0].has_pawn_capture is False
    assert pawn_tries(board) == 2
    assert _matches_calls(board, last)
    assert not _matches_calls(board, replace(last, has_pawn_capture=False))
    assert not _matches_calls(board, Event(False, pawn_tries=1))
    assert _matches_calls(board, Event(False))
    boards = track_positions(belief, None)
    assert boards and all(pawn_tries(chess.Board(fen)) > 0 for fen in boards)


@pytest.mark.parametrize("ruleset", ["cincinnati", "berkeley"])
def test_public_rejection_cannot_create_an_extra_opponent_turn(referee, ruleset):
    game = referee(ruleset)
    game.attempt("e2e4")
    black = restore_belief_snapshot(BeliefState.from_api_state(game.state("example")), None)
    snapshot = serialize_belief(black)
    game.attempt("d7d5")
    assert not game.attempt("e4f5")["move_done"]
    white = BeliefState.from_api_state(game.state("example"))
    assert white.events[-1] == Event(True, "e4f5", move_done=False)
    assert game.attempt("e4d5")["move_done"]
    state = game.state("example")
    del state["rule_variant"]
    after = restore_belief_snapshot(BeliefState.from_api_state(state, ruleset=ruleset), snapshot)
    assert after.ply == 4 and len(after.events) == 3
    assert after.events[-1].capture_square == chess.D5
    assert after.events[-1].captured_kind == ("PAWN" if ruleset == "cincinnati" else None)
    assert after.positions
    # Berkeley also permits Nc3xd5. Cincinnati's positive pawn call before
    # the capture rules out that history, even though the move was hidden.
    occupants = {chess.Board(fen).piece_at(chess.D5) for fen in after.positions}
    expected = {chess.Piece(chess.PAWN, chess.WHITE)}
    if ruleset == "berkeley":
        expected.add(chess.Piece(chess.KNIGHT, chess.WHITE))
    assert occupants == expected
    assert all(event.uci is None for event in after.events if not event.ours)


def test_raw_cincinnati_response_preserves_binary_hint_and_berkeley_masks_private_fields():
    state = {
        "referee_log": [
            {
                "actor": "opponent",
                "move_uci": "c7c6",
                "capture_square": "c6",
                "captured_piece_announcement": "PAWN",
                "next_turn_pawn_tries": 2,
                "next_turn_has_pawn_capture": True,
            }
        ]
    }
    assert read_events(state, "white", ruleset="cincinnati") == (
        Event(False, capture_square=chess.C6, captured_kind="PAWN", has_pawn_capture=True),
    )
    assert read_events(state, "white", ruleset="berkeley") == (Event(False, capture_square=chess.C6),)
    with pytest.raises(ValueError, match="unsupported ruleset"):
        BeliefState.from_api_state({"your_color": "white", "rule_variant": "berkeley_any"})


def test_berkeley_recovery_keeps_mixed_material_and_counts_one_anonymous_loss():
    belief = BeliefState.from_api_state(
        {
            "your_color": "white",
            "rule_variant": "berkeley",
            "your_fen": "8/8/8/8/8/8/3P4/4K3 w - - 0 1",
            "allowed_moves": ["d2e3", "d2d4", "e1e2"],
            "material_summary": {"black": {"pieces_remaining": 5, "pawns_captured": None}},
        }
    )
    assert sum(belief.opponent_pawns) == pytest.approx(4 * 8 / 15)
    assert sum(belief.opponent_pieces) == pytest.approx(4 * 7 / 15)
    boards = [chess.Board(fen) for fen in track_positions(belief, None)]
    assert boards and all(b.is_valid() and b.occupied_co[chess.BLACK].bit_count() == 5 for b in boards)
    assert len({b.pieces_mask(chess.PAWN, chess.BLACK).bit_count() for b in boards}) > 1
    updated = apply_move_result_evidence(belief, uci="d2e3", result={"move_done": True, "capture_square": "e3"})
    assert sum(updated.opponent_pawns) + sum(updated.opponent_pieces) == pytest.approx(3)
    assert updated.opponent_pawns[chess.E3] == updated.opponent_pieces[chess.E3] == 0


def test_berkeley_fallback_prefers_development_to_blind_tries_but_takes_a_known_recapture():
    belief = BeliefState(
        color=chess.WHITE,
        ruleset="berkeley",
        visible_fen="8/8/8/8/8/8/3P4/4K3 w - - 0 1",
        legal_actions=("d2e3", "d2d4", "d2c3"),
    )
    assert fallback_ranked_actions(belief)[0] == "d2d4"
    seen = replace(belief, events=(Event(False, capture_square=chess.E3),))
    assert fallback_ranked_actions(seen)[0] == "d2e3"


def test_berkeley_mates_even_when_a_blind_diagonal_is_offered():
    belief = BeliefState(
        color=chess.WHITE,
        ruleset="berkeley",
        visible_fen="8/8/5KQ1/8/8/8/P7/8 w - - 0 1",
        events=(Event(False, capture_square=chess.H8), Event(True, "a2b3", move_done=False)),
        legal_actions=("g6f7", "a2a3", "g6g7"),
        material_summary={"black": {"pieces_remaining": 1, "pawns_captured": None}},
    )
    assert rank_lone_king(belief)[0] == "g6g7"
    initial = replace(belief, legal_actions=belief.legal_actions + ("a2b3",), events=belief.events[:1])
    order = rank_lone_king(initial)
    assert order[0] == "g6g7" and order[-1] == "a2b3"
    assert sorted(order) == sorted(initial.legal_actions)


@pytest.mark.parametrize("ruleset", ["cincinnati", "berkeley"])
def test_stalemate_warning_with_a_last_piece_that_may_be_pinned(ruleset):
    from stockfish_bot.policy import Weights, _route_bonuses

    board = chess.Board("1n3rk1/2p2p2/7p/8/2q5/8/8/4q2b b - - 13 54")
    belief = BeliefState(
        color=chess.BLACK,
        visible_fen=board.fen(),
        legal_actions=("e1c1", "e1e4"),
        ruleset=ruleset,
        material_summary={"white": {"pieces_remaining": 2, "pawns_captured": 8 if ruleset == "cincinnati" else None}},
    )
    # With Ka1 and a knight on b1, Qc1 pins the knight and stalemates.
    moves = {chess.Move.from_uci(uci): uci for uci in belief.legal_actions}
    assert _route_bonuses(belief, board, moves, Weights())["e1c1"] < 0


def test_berkeley_en_passant_is_known_even_without_a_typed_call_and_survives_restore():
    state = {
        "your_color": "white",
        "rule_variant": "berkeley",
        "your_fen": "8/8/8/4P3/8/8/8/4K3 w - - 0 1",
        "material_summary": {"black": {"pieces_remaining": 16, "pawns_captured": None}},
    }
    belief = BeliefState.from_api_state(state)
    after = apply_move_result_evidence(belief, uci="e5d6", result={"move_done": True, "capture_square": "d5"})
    assert sum(after.opponent_pawns) == pytest.approx(7)
    assert sum(after.opponent_pieces) == pytest.approx(7)
    state["material_summary"]["black"]["pieces_remaining"] = 15
    state["your_fen"] = "8/8/3P4/8/8/8/8/4K3 w - - 0 1"
    restored = restore_belief_snapshot(BeliefState.from_api_state(state), serialize_belief(after))
    assert sum(restored.opponent_pawns) == pytest.approx(7)
    assert sum(restored.opponent_pieces) == pytest.approx(7)
