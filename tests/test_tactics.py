"""Regressions from the local Darkboard games, evaluated from a player's view."""

import chess
import pytest

from stockfish_bot.belief import BeliefState
from stockfish_bot.evidence import Event
from stockfish_bot.policy import Weights, _mate_threats, _route_bonuses, _tactics

WEIGHTS = Weights()


def actions(*attempts):
    return {chess.Move.from_uci(u): u for u in attempts}


def bonuses(board, moves, *, last=None):
    belief = BeliefState(
        color=board.turn,
        visible_fen=board.fen(),
        legal_actions=tuple(moves.values()),
        events=(last or Event(False),),
        ply=30,
    )
    return _route_bonuses(belief, board, moves, WEIGHTS)


@pytest.mark.parametrize("attacker", ["p", "r"])
def test_quiet_back_rank_mate_and_promotion_are_not_limited_to_king_ring_captures(attacker):
    # Either ...Rc1# or ...c1=Q# wins after Ra3. Pushing h3 gives the king h2.
    b = chess.Board(f"3k4/8/8/8/R7/8/2{attacker}3PP/7K w - - 0 1")
    assert b.is_valid()
    assert _mate_threats([b.fen()], actions("a4a3", "h2h3")) == {"a4a3": 800}
    assert _mate_threats([b.mirror().fen()], actions("a5a6", "h7h6")) == {"a5a6": 800}


def test_promoting_pawn_and_rook_count_once_per_board_and_respect_blocking():
    # Seed 5404, White's final turn. Either ...Re1# or ...d1=Q# is possible.
    b = chess.Board("6R1/7N/3k4/5p1p/R3bP2/8/P2pr1PP/7K w - - 0 1")
    assert b.is_valid()
    assert _mate_threats([b.fen()], actions("a4e4", "h2h3", "h2h4", "a4d4")) == {"a4e4": 800}


def test_flight_bonus_is_for_a_boxed_in_king_and_an_advance():
    visible = chess.Board("6R1/7N/8/8/R4P2/8/P5PP/7K w - - 0 1")
    moves = actions("h2h3", "g2g3", "a2a3")
    scores = bonuses(visible, moves)
    assert scores["h2h3"] > scores["g2g3"] > scores["a2a3"]
    visible.remove_piece_at(chess.G2)
    scores = bonuses(visible, actions("h2h3", "a2a3"))
    assert scores["h2h3"] == scores["a2a3"]


def test_losing_the_only_mating_piece_is_costlier_than_losing_a_spare():
    # Seed 5401. A check with Qc2 allows Kxc2 and leaves just K versus KB.
    b = chess.Board("8/8/1k6/3B4/8/3K4/1q6/8 b - - 0 1")
    move = chess.Move.from_uci("b2c2")
    assert b.is_legal(move)
    last_piece = _tactics(b, move, WEIGHTS)
    b.set_piece_at(chess.H8, chess.Piece(chess.ROOK, chess.BLACK))
    assert last_piece < _tactics(b, move, WEIGHTS) < 0


def test_unguarded_queen_recapture_prices_a_possible_unseen_defender():
    # Both surviving samples in seed 5402 missed a defender of d4. An
    # unguarded Qxd4 should not score as winning a free rook.
    b = chess.Board("4k3/8/8/8/3r4/3Q4/7p/3K3R w - - 0 1")
    take = chess.Move.from_uci("d3d4")
    assert b.is_legal(take)
    assert _tactics(b, take, WEIGHTS) < 0
    b.set_piece_at(chess.C3, chess.Piece(chess.PAWN, chess.WHITE))
    assert _tactics(b, take, WEIGHTS) > 0
    b.remove_piece_at(chess.C3)
    b.remove_piece_at(chess.H2)
    assert _tactics(b, take, WEIGHTS) > 0


def test_unsupported_queen_capture_does_not_depend_on_guessing_a_queen():
    # In seed 5403 the pool assigned a queen to g4. A bishop was there.
    b = chess.Board("4k3/7p/8/8/6q1/8/8/3Q2K1 w - - 0 1")
    move = chess.Move.from_uci("d1g4")
    assert b.is_legal(move)
    guessed = _tactics(b, move, WEIGHTS)
    b.set_piece_at(chess.G4, chess.Piece(chess.BISHOP, chess.BLACK))
    assert _tactics(b, move, WEIGHTS) == guessed < 0


def test_announced_pawn_capture_beats_an_unsupported_quiet_retry():
    b = chess.Board("8/8/8/8/3P4/8/2P2P2/1N2K1N1 w - - 0 1")
    moves = actions("f2e3", "g1f3")
    ordinary = bonuses(b, moves)
    called = bonuses(b, moves, last=Event(False, pawn_tries=1))
    assert called["f2e3"] > ordinary["f2e3"]
    assert called["g1f3"] == ordinary["g1f3"]
