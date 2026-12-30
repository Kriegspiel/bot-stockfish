from dataclasses import replace

import chess
import pytest

from stockfish_bot.belief import BeliefState, Event
from stockfish_bot.endgame import _evaluate, _positions, rank_lone_king

QUEEN = "8/8/5KQ1/8/8/8/8/8 w - - 0 1"
ROOK = "8/R7/6K1/8/8/8/8/8 w - - 0 1"


def position(fen=QUEEN, *, events=(), actions=()):
    board = chess.Board(fen)
    return BeliefState(
        color=board.turn,
        visible_fen=fen,
        events=events,
        legal_actions=actions or tuple(m.uci() for m in board.generate_pseudo_legal_moves()),
        material_summary={chess.COLOR_NAMES[not board.turn]: {"pieces_remaining": 1}},
    )


@pytest.mark.parametrize(
    "fen, capture, mate",
    [
        (QUEEN, chess.H8, "g6g7"),
        (ROOK, chess.H8, "a7a8"),
        ("8/8/8/8/8/5kq1/8/8 b - - 0 1", chess.H1, "g3g2"),
    ],
)
def test_last_enemy_capture_locates_king_for_mate(fen, capture, mate):
    belief = position(fen, events=(Event(False, capture_square=capture),))
    order = rank_lone_king(belief)
    assert order[0] == mate
    assert sorted(order) == sorted(belief.legal_actions)


def test_avoids_stalemate_and_hanging_the_queen_when_mate_is_unavailable():
    belief = position(events=(Event(False, capture_square=chess.H8),), actions=("g6f7", "g6g8", "g6g5"))
    assert rank_lone_king(belief)[0] == "g6g5"


def test_refusals_intersect_without_advancing_the_enemy_king():
    one = position(events=(Event(True, "f6g7", move_done=False),))
    two = replace(one, events=one.events + (Event(True, "f6f7", move_done=False),))
    assert _positions(one, chess.Board(QUEEN))[0] == chess.BB_F8 | chess.BB_H8
    assert _positions(two, chess.Board(QUEEN))[0] == chess.BB_F8
    # The quiet Qf7 stalemates Kh8 even if samples only contain Kf8.
    one = replace(one, legal_actions=("g6f7", "g6g7"), positions=("5k2/8/5KQ1/8/8/8/8/8 w - - 0 1",))
    assert rank_lone_king(one)[0] == "g6g7"


def test_referee_file_check_and_quiet_king_reply_from_visible_turns():
    fen = "8/7R/6K1/8/8/8/8/8 w - - 0 1"
    belief = BeliefState.from_api_state(
        {
            "your_color": "white",
            "your_fen": fen,
            "referee_turns": [
                {"black": [{"kind": "capture", "actor": "opponent", "messages": ["Piece captured at H8"]}]},
                {
                    "white": [{"actor": "self", "move_uci": "a7h7", "messages": ["Move complete", "Check on file"]}],
                    "black": [{"actor": "opponent", "messages": ["Move complete"]}],
                },
            ],
        }
    )
    assert _positions(belief, chess.Board(fen))[0] == chess.BB_G8


def test_repeated_route_loses_priority_even_with_similar_control():
    actions = ("a7b7", "a7c7")
    repeated = position(
        ROOK,
        actions=actions,
        events=(
            Event(False, capture_square=chess.H8),
            Event(True, "a7b7"),
            Event(False),
            Event(True, "b7a7"),
            Event(False),
        ),
    )
    assert _positions(repeated, chess.Board(ROOK))[1] == {"a7b7": 1}
    assert rank_lone_king(repeated)[0] == "a7c7"


@pytest.mark.parametrize("fen", [QUEEN, ROOK, "8/8/4k3/8/8/8/3p4/2r5 b - - 0 1"])
def test_single_king_branches_agree_with_legal_chess_replies(fen):
    own = chess.Board(fen)
    kings, _ = _positions(position(fen), own)
    for square in chess.scan_forward(kings):
        full = own.copy(stack=False)
        full.set_piece_at(square, chess.Piece(chess.KING, not own.turn))
        for move in own.generate_pseudo_legal_moves():
            result = _evaluate(own, chess.BB_SQUARES[square], move)
            if not full.is_legal(move):
                assert result.risk == 3
                continue
            full.push(move)
            if full.is_checkmate():
                assert result.risk == 0 and result.cost < 0
            elif full.is_stalemate():
                assert result.risk == 2
            elif any(full.is_capture(reply) for reply in full.legal_moves):
                assert result.risk in (1, 2)
            else:
                assert result.risk == 0
                assert result.worst == sum(chess.BB_SQUARES[reply.to_square] for reply in full.legal_moves)
            full.pop()


def test_unsupported_and_inconsistent_states_defer():
    for belief in (
        replace(position(), material_summary={}),
        replace(position(), material_summary={"black": {"pieces_remaining": True}}),
        replace(position(), material_summary={"black": {"pieces_remaining": 2}}),
        position(events=(Event(False, capture_square=chess.F6),)),
        position("7k/8/5KQ1/8/8/8/8/8 w - - 0 1"),
        position("8/8/5KB1/8/8/8/8/8 w - - 0 1"),
        position(actions=("junk",)),
    ):
        assert rank_lone_king(belief) is None


def test_attempt_plan_is_conditioned_on_a_hypothetical_rejection():
    belief = replace(position("8/8/8/8/8/8/8/2RK4 w - - 0 1"), seconds_left=5)
    plan = rank_lone_king(belief)
    assert plan[0] == "d1d2"
    retry = replace(
        belief,
        events=(Event(True, plan[0], move_done=False),),
        legal_actions=tuple(m for m in belief.legal_actions if m != plan[0]),
    )
    # The rejected approach restricts their king to d3/e3.
    assert _positions(retry, chess.Board(retry.visible_fen))[0] == chess.BB_D3 | chess.BB_E3
    assert plan[1:] == rank_lone_king(retry)


def test_large_army_skips_the_extra_turn_of_lookahead(monkeypatch):
    from stockfish_bot import endgame

    belief = position("8/8/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1")
    evaluate = endgame._evaluate
    roots = []

    def record(board, kings, move):
        roots.append(board.fen())
        return evaluate(board, kings, move)

    monkeypatch.setattr(endgame, "_evaluate", record)
    order = rank_lone_king(belief)
    assert sorted(order) == sorted(belief.legal_actions)
    assert set(roots) == {belief.visible_fen}


def test_when_the_rook_cannot_be_defended_immediately_the_king_approaches():
    belief = position("8/8/8/4K3/8/8/8/R7 w - - 0 1")
    assert rank_lone_king(belief)[0] == "e5d4"


def test_our_last_capture_can_leave_the_enemy_in_check_before_their_reply():
    belief = position(
        "8/7R/6K1/8/8/8/8/8 w - - 0 1",
        events=(Event(True, "a7h7", capture_square=chess.H7, checks=("CHECK_FILE",)), Event(False)),
    )
    mask, _ = _positions(belief, chess.Board(belief.visible_fen))
    assert mask == chess.BB_G1 | chess.BB_G2 | chess.BB_G3 | chess.BB_G4 | chess.BB_G8


def test_stalemate_risk_extends_to_positions_with_a_blocked_pawn():
    from stockfish_bot.endgame import king_mobility_scores

    # The unseen pawn on h3 may have no advance or captures. Qc8
    # stalemates Ke7 while the safe rook retreat retains mating chances.
    board = chess.Board("8/8/3N3R/4P3/6Q1/2P1RP2/P6P/2K5 w - - 0 1")
    moves = {chess.Move.from_uci(uci): uci for uci in ("g4c8", "e3e1")}
    scores = king_mobility_scores(board, moves)
    assert scores["g4c8"] < 0 < scores["e3e1"]


def test_small_mixed_army_looks_past_a_quiet_cycle(monkeypatch):
    from stockfish_bot import endgame

    belief = position("8/8/8/8/B3K3/3N4/8/2R5 w - - 0 1")
    evaluate = endgame._evaluate
    visited = set()

    def record(board, kings, move):
        visited.add(board.board_fen())
        return evaluate(board, kings, move)

    monkeypatch.setattr(endgame, "_evaluate", record)
    assert rank_lone_king(belief)
    assert len(visited) > 1
    visited.clear()
    assert rank_lone_king(replace(belief, seconds_left=6))
    assert len(visited) == 1


def test_rook_shuttle_can_risk_a_pawn_without_risking_mate_material():
    # Seed 3001. After Rh5, ...Kd6 and Rh6+ the same friendly board can
    # return indefinitely. Every alternative either risks material or draws.
    check = Event(True, "h5h6", checks=("CHECK_RANK",))
    cycle = (Event(True, "h6h5"), Event(False), check, Event(False))
    belief = position("8/8/7R/6P1/1PK5/8/8/8 w - - 0 1", events=(check, Event(False)) + cycle * 2)
    board = chess.Board(belief.visible_fen)
    kings, repeats = _positions(belief, board)
    assert repeats["h6h5"] == 2
    assert _evaluate(board, kings, chess.Move.from_uci("h6h5")).risk == 0
    first = rank_lone_king(belief)[0]
    assert _evaluate(board, kings, chess.Move.from_uci(first)).risk == 1

    # If the only alternatives expose the rook, keep it and try again.
    forced = replace(belief, legal_actions=("h6a6", "h6h5", "h6g6"))
    assert rank_lone_king(forced)[0] == "h6h5"
