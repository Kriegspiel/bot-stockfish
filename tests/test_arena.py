"""The optional local match runner must respect the live API's visibility rules."""

import json
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def arena(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import arena

    return arena


@pytest.mark.parametrize("rules", [None, "cincinnati", "berkeley"])
def test_match_pairs_use_both_colors_and_separate_caps(arena, monkeypatch, capsys, rules):
    options = ["--ruleset", rules] if rules else []
    monkeypatch.setattr(sys, "argv", ["arena", "--pairs", "2", "--seed", "55", *options])
    monkeypatch.setattr(arena, "player", lambda source, args: nullcontext(source))
    results = iter(("win", "loss", "draw", "capped"))

    def fake_game(players, color, seed, max_plies, *, moves, ruleset):
        assert ruleset == (rules or "wild16")
        return {"outcome": next(results), "seed": seed, "candidate_color": color}

    monkeypatch.setattr(arena, "play", fake_game)
    arena.main()
    *games, summary = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(game["seed"], game["candidate_color"]) for game in games] == [
        (55, "white"),
        (55, "black"),
        (56, "white"),
        (56, "black"),
    ]
    assert summary["completed"] == 3
    assert summary["config"]["ruleset"] == (rules or "wild16")
    assert summary["outcomes"] == {"win": 1, "loss": 1, "draw": 1, "capped": 1}


def test_wild16_projection_private_retry_and_public_capture(arena):
    pytest.importorskip("kriegspiel")
    referee = arena.Referee()
    referee.attempt("e2e4")
    referee.attempt("d7d5")
    white = referee.state("local")
    assert white["your_fen"] == "8/8/8/8/4P3/8/PPPP1PPP/RNBQKBNR w - - 0 1"
    assert white["referee_turns"][-1]["white"][0]["messages"] == ["1 pawn try"]
    assert "d7d5" not in json.dumps(white)
    assert not referee.attempt("e4f5")["move_done"]
    assert referee.state("local")["referee_turns"][-1]["white"][-1]["kind"] == "illegal_move"
    with pytest.raises(ValueError, match="repeated"):
        referee.attempt("e4f5")
    assert referee.attempt("e4d5")["capture_square"] == "d5"
    black = referee.state("local")
    assert black["ply_count"] == 3
    assert "illegal_move" not in json.dumps(black)
    assert "e4f5" not in json.dumps(black)
    capture = black["referee_turns"][-1]["white"][-1]
    assert capture["actor"] == "opponent"
    assert capture["move_uci"] is None
    assert capture["messages"] == ["Pawn captured at D5"]
    assert black["referee_log"][-2]["announcement"] == "Opponent move — Pawn captured at D5"
    assert black["referee_log"][-2]["capture_square"] is None
    for uci in ("d8d5", "b1c3", "d5e5"):
        referee.attempt(uci)
    white = referee.state("local")
    assert white["referee_turns"][-2]["black"][-1]["messages"] == ["Move complete", "Check on file"]


@pytest.mark.parametrize("ruleset", ["cincinnati", "berkeley"])
def test_public_retry_hides_coordinates_and_does_not_advance_turn(arena, ruleset):
    pytest.importorskip("kriegspiel")
    referee = arena.Referee(ruleset)
    cincinnati = ruleset == "cincinnati"
    initial = referee.state("local")
    assert initial["rule_variant"] == ruleset
    assert ("a2b3" in initial["allowed_moves"]) is not cincinnati
    assert referee.attempt("e2e4")["next_turn_has_pawn_capture"] is (False if cincinnati else None)
    assert referee.attempt("d7d5")["next_turn_has_pawn_capture"] is (True if cincinnati else None)
    assert not referee.attempt("e4f5")["move_done"]
    white = referee.state("local")
    assert white["move_number"] == white["ply_count"] == 3
    assert "e4f5" not in white["allowed_moves"]
    assert white["referee_turns"][-1]["white"][-1]["move_uci"] == "e4f5"
    assert referee.attempt("e4d5")["captured_piece_announcement"] == ("PAWN" if cincinnati else None)
    black = referee.state("local")
    assert black["ply_count"] == 4
    assert referee.plies == 3
    illegal, capture = black["referee_turns"][-1]["white"][-2:]
    assert illegal["message"] == "Opponent move — Illegal move"
    assert illegal["kind"] == "illegal_move"
    assert illegal["move_uci"] is capture["move_uci"] is None
    assert capture["messages"] == ["Pawn captured at D5" if cincinnati else "Capture done at D5"]
    assert black["material_summary"]["black"] == {"pieces_remaining": 15, "pawns_captured": 1 if cincinnati else None}
    assert "e4f5" not in json.dumps(black)
    assert "e4d5" not in json.dumps(black)


@pytest.mark.parametrize(
    "ruleset, tries, has_capture, notice",
    [
        ("wild16", 2, None, "2 pawn tries"),
        ("cincinnati", None, True, "Has pawn capture"),
        ("berkeley", None, None, None),
    ],
)
def test_pawn_notices_do_not_expose_hidden_counts(arena, ruleset, tries, has_capture, notice):
    pytest.importorskip("kriegspiel")
    referee = arena.Referee(ruleset)
    for uci in ("e2e4", "d7d5", "d2d4", "e7e5"):
        reply = referee.attempt(uci)
    assert reply["next_turn_pawn_tries"] == tries
    assert reply["next_turn_has_pawn_capture"] is has_capture
    state = referee.state("local")
    if notice:
        assert state["referee_turns"][-1]["white"][0]["messages"] == [notice]
    else:
        assert "status" not in json.dumps(state["referee_turns"])


@pytest.mark.parametrize("ruleset", ["wild16", "cincinnati", "berkeley"])
def test_en_passant_attempt_announces_victim_square_only(arena, ruleset):
    pytest.importorskip("kriegspiel")
    referee = arena.Referee(ruleset)
    for uci in ("e2e4", "a7a6", "e4e5", "d7d5"):
        referee.attempt(uci)
    state = referee.state("local")
    assert state["your_fen"].split()[3] == "-"
    assert {"e5d6", "e5f6"} <= set(state["allowed_moves"])
    capture = referee.attempt("e5d6")
    assert capture["capture_square"] == "d5"
    assert capture["en_passant_announced"] is None
    assert capture["captured_piece_announcement"] == (None if ruleset == "berkeley" else "PAWN")
    assert "e5d6" not in json.dumps(referee.state("local"))


@pytest.mark.parametrize("ruleset", ["cincinnati", "berkeley"])
def test_capturing_a_knight_does_not_disclose_its_identity(arena, ruleset):
    pytest.importorskip("kriegspiel")
    referee = arena.Referee(ruleset)
    for uci in ("e2e4", "g8f6", "e4e5", "a7a6"):
        referee.attempt(uci)
    reply = referee.attempt("e5f6")
    assert reply["capture_square"] == "f6"
    assert reply["captured_piece_announcement"] == ("PIECE" if ruleset == "cincinnati" else None)
    capture = referee.state("local")["referee_turns"][-1]["white"][-1]
    assert capture["messages"] == ["Piece captured at F6" if ruleset == "cincinnati" else "Capture done at F6"]


@pytest.mark.parametrize("ruleset", ["wild16", "cincinnati", "berkeley"])
def test_match_counts_checkmate_on_last_ply(arena, ruleset):
    pytest.importorskip("kriegspiel")

    class Player:
        def __init__(self, moves):
            self.moves = iter(moves)

        def send(self, payload):
            pass

        def recv(self):
            return next(self.moves)

    players = {"candidate": Player(["e7e5", "d8h4"]), "opponent": Player(["f2f3", "g2g4"])}
    game = arena.play(players, "black", 3, 4, moves=True, ruleset=ruleset)
    assert game["ruleset"] == ruleset
    assert game["outcome"] == "win"
    assert game["reason"] == "CHECKMATE_BLACK_WINS"
    assert game["attempts_by_ply"] == [["f2f3"], ["e7e5"], ["g2g4"], ["d8h4"]]


@pytest.mark.skipif(not shutil.which("stockfish"), reason="local Stockfish binary required")
def test_fixed_depth_identical_checkout_replays_both_colors():
    pytest.importorskip("kriegspiel")
    output = subprocess.check_output(
        [
            sys.executable,
            str(ROOT / "scripts" / "arena.py"),
            "--opponent",
            str(ROOT),
            "--moves",
            "--samples",
            "1",
            "--depth",
            "1",
            "--max-plies",
            "4",
        ],
        text=True,
        timeout=30,
    )
    first, second, summary = [json.loads(line) for line in output.splitlines()]
    assert first["attempts_by_ply"] == second["attempts_by_ply"]
    assert summary["outcomes"]["capped"] == 2


def test_offline_weights_reach_only_the_requested_policy(arena, monkeypatch):
    from stockfish_bot import policy

    monkeypatch.setattr(arena.chess.engine.SimpleEngine, "popen_uci", lambda path: MagicMock())
    weights = policy.Weights(advance=14.4)
    seen = []

    def rank(belief, *, engine, config):
        seen.append(config.weights)
        return ("e2e4",)

    monkeypatch.setattr(policy, "ranked_actions_with_engine", rank)
    config = SimpleNamespace(stockfish="unused", depth=3, samples=2, multipv=8, time_limit=0)
    state = {
        "your_color": "white",
        "ply_count": 0,
        "allowed_moves": ["e2e4"],
        "your_fen": "8/8/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
    }
    for overrides in ({"advance": 14.4}, None):
        conn = MagicMock()
        conn.recv.side_effect = [(state, 123), {"move_done": True}, None]
        arena._worker(conn, ROOT, config, overrides)
    assert seen == [weights, policy.Weights()]


@pytest.mark.parametrize("runtime_seeds, expected", [(False, 123), (True, None)])
def test_runtime_mode_uses_the_game_state_for_stockfish(arena, monkeypatch, runtime_seeds, expected):
    from stockfish_bot import policy

    monkeypatch.setattr(arena.chess.engine.SimpleEngine, "popen_uci", lambda path: MagicMock())
    seen = []

    def rank(belief, *, engine, config):
        seen.append((config.random_seed, belief.game_id))
        return ("e2e4",)

    monkeypatch.setattr(policy, "ranked_actions_with_engine", rank)
    config = SimpleNamespace(stockfish="unused", depth=3, samples=2, multipv=8, time_limit=0, runtime_seeds=runtime_seeds)
    state = {
        "your_color": "white",
        "game_id": "arena-42",
        "ply_count": 0,
        "allowed_moves": ["e2e4"],
        "your_fen": "8/8/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
    }
    conn = MagicMock()
    conn.recv.side_effect = [(state, 123), {"move_done": True}, None]
    arena._worker(conn, ROOT, config, None)
    assert seen == [(expected, "arena-42")]


def test_pinned_darkboard_uses_checkout_defaults_in_the_worker(arena, monkeypatch, tmp_path):
    env = {"DARKBOARD_PRIORS_PATH": "foreign.json", "DARKBOARD_MODEL_CONTACT": "1.25", "PATH": "bin"}
    monkeypatch.setattr(arena.os, "environ", env)
    assert arena._darkboard_source(SimpleNamespace()) == arena.WORKSPACE / "bot-darkboard-mcts" / "src"
    assert env["DARKBOARD_PRIORS_PATH"] == "foreign.json"
    assert arena._darkboard_source(SimpleNamespace(darkboard_root=tmp_path)) == tmp_path / "src"
    assert env == {"PATH": "bin"}
