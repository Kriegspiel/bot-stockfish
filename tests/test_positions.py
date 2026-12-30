import random
from dataclasses import replace

import chess
import pytest

from stockfish_bot.belief import (
    BeliefState,
    apply_move_result_evidence,
    opponent_material_counts,
    restore_belief_snapshot,
    serialize_belief,
)
from stockfish_bot.evidence import Event, check_direction, read_events
from stockfish_bot.policy import sample_hypothesis_boards
from stockfish_bot.positions import (
    POOL_SIZE,
    _advance,
    _matches_calls,
    _matches_capture,
    pawn_tries,
    track_positions,
)


def opening(side="white"):
    board = chess.Board()
    color = side == "white"
    for square in chess.scan_forward(board.occupied_co[not color]):
        board.remove_piece_at(square)
    board.turn = color
    return BeliefState.from_api_state(
        {
            "game_id": "test",
            "your_color": side,
            "your_fen": board.fen(),
            "allowed_moves": [m.uci() for m in board.generate_legal_moves()],
            "material_summary": {
                opponent: {"pieces_remaining": 16, "pawns_captured": 0} for opponent in ("white", "black")
            },
        }
    )


def test_player_projection_is_authoritative_without_replay_or_opponent_coordinates():
    turns = [
        {
            "white": [{"actor": "self", "kind": "move", "messages": ["Move complete"], "move_uci": "d2d4"}],
            "black": [
                {"kind": "status", "message": "No pawn captures"},
                {
                    "actor": "opponent",
                    "kind": "capture",
                    "move_uci": "h8h1",
                    "message": "Opponent move — Piece captured at H1 · Double check · Check on rank · Check by knight",
                },
            ],
        },
        {
            "white": [
                {"kind": "status", "message": "2 pawn tries"},
                {"kind": "illegal_move", "actor": "self", "move_uci": "e1d2"},
            ],
        },
    ]
    state = {
        "referee_turns": turns,
        "scoresheet": {"turns": turns},
        "referee_log": [{"ply": 2, "announcement": "Opponent move — Pawn captured at D4"}],
        "full_fen": chess.STARTING_FEN,
    }
    expected = (
        Event(True, "d2d4", pawn_tries=0),
        Event(
            False, checks=("CHECK_RANK", "CHECK_KNIGHT"), capture_square=chess.H1, captured_kind="PIECE", pawn_tries=2
        ),
        Event(True, "e1d2", move_done=False),
    )
    assert read_events(state, "white") == expected
    del state["referee_turns"]
    assert read_events(state, "white") == expected
    del state["scoresheet"]
    assert read_events(state, "white") == (Event(False, capture_square=chess.D4, captured_kind="PAWN"),)


def test_exact_opening_and_all_twenty_possible_first_moves():
    white = opening()
    assert track_positions(white, None) == (chess.STARTING_FEN,)
    black = replace(opening("black"), events=(Event(False, pawn_tries=0),))
    samples = sample_hypothesis_boards(black, count=64, rng=random.Random(7))
    expected = set()
    board = chess.Board()
    for move in list(board.generate_legal_moves()):
        board.push(move)
        expected.add(board.board_fen())
        board.pop()
    assert {b.board_fen() for b in samples} == expected
    assert all(b.castling_rights == chess.BB_CORNERS and not b.is_check() and b.is_valid() for b in samples)


def test_resume_filters_private_retries_and_counts_only_public_moves():
    first = restore_belief_snapshot(opening(), None)
    after_push = apply_move_result_evidence(first, uci="d2d4", result={"move_done": True})
    turn = replace(
        first,
        visible_fen="8/8/8/8/3P4/8/PPP1PPPP/RNBQKBNR w - - 0 1",
        legal_actions=("d4c5", "d4e5", "d4d5"),
        events=(Event(True, "d2d4", pawn_tries=0), Event(False, pawn_tries=1)),
    )
    belief = restore_belief_snapshot(turn, serialize_belief(after_push))
    assert len(belief.positions) == 2
    assert all(pawn_tries(chess.Board(fen)) == 1 for fen in belief.positions)
    snapshot = serialize_belief(apply_move_result_evidence(belief, uci="d4e5", result={"move_done": False}))
    assert snapshot["position_cursor"] == 2
    rejected = replace(turn, events=(*turn.events, Event(True, "d4e5", False)), legal_actions=("d4c5", "d4d5"))
    filtered = restore_belief_snapshot(rejected, snapshot)
    assert len(filtered.positions) == 1
    assert chess.Board(filtered.positions[0]).piece_at(chess.C5) == chess.Piece(chess.PAWN, chess.BLACK)
    assert restore_belief_snapshot(rejected, serialize_belief(filtered)).positions == filtered.positions
    assert restore_belief_snapshot(rejected, None).positions == filtered.positions


def test_promotions_pins_and_en_passant_match_referee_counting():
    assert pawn_tries(chess.Board("6k1/8/8/8/8/8/3p4/2B4K b - - 0 1")) == 1
    assert pawn_tries(chess.Board("3r3k/8/8/8/8/4n3/3P4/3K4 w - - 0 1")) == 0
    before = chess.Board("7k/8/8/8/3pP3/8/8/K7 b - e3 0 1")
    assert pawn_tries(before) == 1
    ep = chess.Move.from_uci("d4e3")
    assert not _matches_capture(before, ep, Event(False, capture_square=chess.E3))
    capture = Event(False, capture_square=chess.E4, captured_kind="PAWN", pawn_tries=0)
    boards = _advance([before], capture, chess.WHITE, random.Random(1))
    assert len(boards) == 1 and boards[0].piece_at(chess.E3) == chess.Piece(chess.PAWN, chess.BLACK)
    assert boards[0].piece_at(chess.E4) is None


@pytest.mark.parametrize(
    "attacker,king,direction",
    [
        ("b2", "a1", "CHECK_LONG_DIAGONAL"),
        ("f3", "e2", "CHECK_SHORT_DIAGONAL"),
        ("c6", "a8", "CHECK_LONG_DIAGONAL"),
        ("f6", "h8", "CHECK_LONG_DIAGONAL"),
        ("f3", "e1", "CHECK_KNIGHT"),
        ("b4", "g4", "CHECK_RANK"),
        ("f8", "f1", "CHECK_FILE"),
    ],
)
def test_direction_relative_to_checked_king(attacker, king, direction):
    assert check_direction(chess.parse_square(attacker), chess.parse_square(king)) == direction


def test_check_direction_and_absence_are_hard_constraints():
    board = chess.Board("4r2k/8/8/8/8/5n2/8/4K3 w - - 0 1")
    assert _matches_calls(board, Event(False, checks=("CHECK_FILE", "CHECK_KNIGHT")))
    assert not _matches_calls(board, Event(False, checks=("CHECK_KNIGHT",)))
    assert not _matches_calls(board, Event(False))
    assert not _matches_calls(board, Event(False, checks=("CHECK_FILE", "CHECK_RANK")))


def test_cold_recovery_respects_visible_calls_material_and_castling():
    belief = replace(
        opening(),
        visible_fen="8/8/8/8/8/8/8/4K2R w - - 0 1",
        legal_actions=("e1g1", "e1f2", "h1h4"),
        material_summary={"black": {"pieces_remaining": 2, "pawns_captured": 8}},
        events=(Event(False, capture_square=chess.H4, captured_kind="PIECE", pawn_tries=0),),
    )
    boards = sample_hypothesis_boards(belief, count=POOL_SIZE, rng=random.Random(1))
    assert boards
    for board in boards:
        assert board.is_valid() and not board.is_check()
        assert board.has_kingside_castling_rights(chess.WHITE)
        assert board.piece_at(chess.H4).color == chess.BLACK
        assert board.occupied_co[chess.BLACK].bit_count() == 2


def test_cold_recovery_does_not_send_impossible_check_to_stockfish():
    belief = replace(opening(), events=(Event(False, checks=("CHECK_FILE",)),))
    assert not track_positions(belief, None)  # e2 is occupied by a friendly pawn.


def test_capture_counts_reserve_a_king_after_hidden_promotions():
    assert opponent_material_counts(
        opponent=chess.BLACK, material_summary={"black": {"pieces_remaining": 2, "pawns_captured": 4}}
    ) == (2, 1)


def test_legacy_and_partial_checkpoints_restart_from_public_evidence():
    belief = opening()
    for snapshot in (
        {},
        {"position_cursor": 3, "positions": ["bad"]},
        {"position_cursor": 0, "positions": [123, "bad", chess.Board.empty().fen()]},
    ):
        restored = restore_belief_snapshot(belief, snapshot)
        assert restored.positions == (chess.STARTING_FEN,)


def test_knight_check_can_reveal_a_promotion_that_was_never_announced():
    belief = replace(
        opening(),
        visible_fen="8/8/8/8/8/8/8/4K2R w - - 0 1",
        legal_actions=("e1d1", "e1f1", "e1d2", "e1e2"),
        material_summary={"black": {"pieces_remaining": 2, "pawns_captured": 7}},
        events=(Event(False, checks=("CHECK_KNIGHT",), pawn_tries=0),),
    )
    boards = sample_hypothesis_boards(belief, count=8, rng=random.Random(1))
    assert boards and all(b.knights & b.checkers_mask() for b in boards)


def test_contradicted_opening_replays_before_synthesizing_a_replacement():
    # With three hidden White moves before ...d4, a pawn try after that
    # push is strong evidence. A narrow sample can miss every explanation.
    belief = replace(
        opening("black"),
        game_id="arena-2306",
        legal_actions=("d4c3", "d4e3", "d8e7"),
        visible_fen="rnbqkbnr/ppp2ppp/8/8/3p4/8/8/8 b - - 0 1",
        events=(
            Event(False, pawn_tries=0),
            Event(True, "d7d5", pawn_tries=0),
            Event(False, pawn_tries=0),
            Event(True, "e7e5", pawn_tries=0),
            Event(False, capture_square=chess.E5, captured_kind="PAWN", pawn_tries=0),
            Event(True, "d5d4", pawn_tries=1),
            Event(False, pawn_tries=1),
        ),
    )
    boards = track_positions(belief, None)
    assert 0 < len(boards) <= POOL_SIZE
    assert all(chess.Board(fen).fullmove_number == 4 for fen in boards)
    actual = chess.Board()
    for uci in ("g1f3", "d7d5", "e2e3", "e7e5", "f3e5", "d5d4", "d1f3"):
        actual.push_uci(uci)
    assert actual.board_fen() in {chess.Board(fen).board_fen() for fen in boards}
