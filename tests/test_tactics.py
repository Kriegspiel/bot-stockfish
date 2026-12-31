"""Regressions from the local Darkboard games, evaluated from a player's view."""

import chess
import pytest

from stockfish_bot.belief import BeliefState
from stockfish_bot.evidence import Event
from stockfish_bot.policy import (
    Weights,
    _attacked_queens,
    _mate_threats,
    _route_bonuses,
    _tactics,
)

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
def test_quiet_back_rank_mate_and_promotion_are_not_limited_to_king_ring_captures(
    attacker,
):
    # Either ...Rc1# or ...c1=Q# wins after Ra3. Pushing h3 gives the king h2.
    b = chess.Board(f"3k4/8/8/8/R7/8/2{attacker}3PP/7K w - - 0 1")
    assert b.is_valid()
    assert _mate_threats([b.fen()], actions("a4a3", "h2h3")) == {"a4a3": 800}
    assert _mate_threats([b.mirror().fen()], actions("a5a6", "h7h6")) == {"a5a6": 800}


def test_promoting_pawn_and_rook_count_once_per_board_and_respect_blocking():
    # Seed 5404, White's final turn. Either ...Re1# or ...d1=Q# is possible.
    b = chess.Board("6R1/7N/3k4/5p1p/R3bP2/8/P2pr1PP/7K w - - 0 1")
    assert b.is_valid()
    assert _mate_threats([b.fen()], actions("a4e4", "h2h3", "h2h4", "a4d4")) == {
        "a4e4": 800
    }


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
    # Unlike the pinned queen in seed 5402, this queen can escape.
    b = chess.Board("4k3/8/8/8/3r4/3Q4/7p/2K4R w - - 0 1")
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


def test_pinned_queen_can_take_the_pinning_piece():
    # The two surviving worlds in seed 5402 agree on the pin. No retreat
    # saves the queen in the recorded game. Take material in return.
    b = chess.Board("4r3/n1p1k3/p2p4/R2p4/3r4/3Q1P2/P4P1P/3K3R w - - 0 2")
    assert b.is_valid() and b.is_pinned(b.turn, chess.D3)
    assert _tactics(b, chess.Move.from_uci("d3d4"), WEIGHTS, _attacked_queens(b)) > 0


def test_blocking_the_diagonal_can_save_an_attacked_queen():
    # Seed 5403. The bishop on g4 can take on d1 after Bd2, but not f3.
    b = chess.Board("r2qk2r/p1p1bpp1/2p5/3p2Np/3P2b1/2N5/PPP2PP1/R1BQR1K1 w kq - 0 13")
    before = b.fen()
    threatened = _attacked_queens(b)
    assert threatened == chess.BB_D1
    block, ignore = chess.Move.from_uci("f2f3"), chess.Move.from_uci("c1d2")
    assert b.is_legal(block) and b.is_legal(ignore)
    assert _tactics(b, block, WEIGHTS, threatened) == _tactics(b, block, WEIGHTS)
    assert _tactics(b, ignore, WEIGHTS, threatened) < _tactics(b, ignore, WEIGHTS)
    assert b.fen() == before and not b.move_stack


def test_countercheck_that_prevents_the_capture_saves_a_stationary_queen():
    b = chess.Board("4k3/p6p/8/8/6b1/8/5PP1/1K1Q3R w - - 0 1")
    move = chess.Move.from_uci("h1e1")
    assert b.is_valid() and b.is_legal(move) and b.gives_check(move)
    assert _attacked_queens(b) == chess.BB_D1
    assert _tactics(b, move, WEIGHTS, _attacked_queens(b)) == _tactics(b, move, WEIGHTS)


@pytest.mark.parametrize("piece,value", [("Q", 900), ("R", 500)])
def test_stationary_major_attacked_by_pawn_can_be_saved_by_a_pin(piece, value):
    from stockfish_bot.policy import _pawn_threats

    board = chess.Board(f"3k4/p7/8/3p4/4{piece}3/8/8/R5K1 w - - 0 1")
    threats = _pawn_threats(board)
    before = board.fen()
    assert board.is_valid() and threats == chess.BB_E4
    pin = chess.Move.from_uci("a1d1")
    wait = chess.Move.from_uci("g1h1")
    assert _tactics(board, pin, WEIGHTS, threats) == _tactics(board, pin, WEIGHTS)
    assert _tactics(board, wait, WEIGHTS, threats) == _tactics(board, wait, WEIGHTS) - value * WEIGHTS.exposure
    assert board.fen() == before


def test_interposing_a_major_on_the_checking_line_costs_more_than_a_quiet_attack():
    block = chess.Move.from_uci("a2d2")
    checked = chess.Board("3rk3/pp6/8/8/8/8/Q7/3K4 w - - 0 1")
    quiet = chess.Board("3rk3/pp6/8/8/8/8/Q7/4K3 w - - 0 1")
    assert checked.is_check() and checked.is_legal(block) and quiet.is_legal(block)
    assert _tactics(checked, block, WEIGHTS) < _tactics(quiet, block, WEIGHTS) < 0


@pytest.mark.parametrize(
    "count, attacked, expected",
    [(7, 0, "d3d2"), (8, 0, "d3d4"), (9, 2, "d3d4"), (9, 3, "d3d2")],
)
def test_sparse_or_threatened_pool_changes_queen_capture_risk(
    count, attacked, expected
):
    from stockfish_bot.policy import StockfishConfig, ranked_actions_with_engine

    # Under the same neutral engine evaluation, a queen can take a free
    # knight in a broad pool. A sparse pool or a bishop bearing on d3
    # in one third of samples warrants the protected retreat to d2.
    safe = "b3k3/7p/8/8/3n4/3Q4/8/2K4R w - - 0 1"
    danger = "4k3/7p/8/5b2/3n4/3Q4/8/2K4R w - - 0 1"
    assert chess.Board(safe).is_valid() and chess.Board(danger).is_valid()
    belief = BeliefState(
        color=chess.WHITE,
        visible_fen="8/8/8/8/8/3Q4/8/2K4R w - - 0 1",
        legal_actions=("d3d2", "d3d4"),
        positions=(safe,) * (count - attacked) + (danger,) * attacked,
        ply=42,
    )
    order = ranked_actions_with_engine(
        belief, engine=None, config=StockfishConfig(sample_count=0)
    )
    assert order[0] == expected
