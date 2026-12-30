"""Offline tuning decisions and restart behavior, without a UCI or network dependency."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def tune(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import tune

    return tune


@pytest.fixture
def args(tmp_path, monkeypatch, tune):
    def player(source, config, *, weights):
        return nullcontext((config.depth, config.samples, weights))

    monkeypatch.setattr(tune.arena, "player", player)
    monkeypatch.setattr(tune, "experiment", lambda a: {"seed": a.seed, "sources": "test"})
    return SimpleNamespace(state=tmp_path / "tuning.json", iterations=1, seed=10, max_plies=400, stockfish="unused")


def test_perturbation_schedule_is_bounded_and_covers_both_directions(tune):
    defaults = tune.DEFAULTS
    for index, (key, value) in enumerate(defaults.items()):
        assert tune.propose(defaults, index) == {**defaults, key: value * 1.2}
        assert tune.propose(defaults, index + len(defaults)) == {**defaults, key: value * 0.8}
        upper = {**defaults, key: value * 2}
        assert tune.propose(upper, index)[key] < upper[key]
        near_lower = {**defaults, key: value * 0.51}
        assert tune.propose(near_lower, index + len(defaults))[key] == value / 2


def test_exact_pair_test_ignores_ties_and_counts_caps_conservatively(tune):
    wins = [["win", "draw"]]
    split = [["win", "loss"]]
    loss = [["draw", "capped"]]
    result = tune.summarize(wins * 9 + loss + split * 14)
    assert result["games"] == {"win": 23, "draw": 10, "loss": 14, "capped": 1}
    assert (result["pairs_won"], result["pairs_lost"]) == (9, 1)
    assert result["margin"] == 4
    assert result["sign_p"] == 11 / 1024
    assert not tune.confirmed(result)
    assert not tune.confirmed(tune.summarize(wins * 9 + split * 15))
    assert tune.confirmed(tune.summarize(wins * 10 + split * 14))
    assert not tune.confirmed(tune.summarize(split * 24))


def test_interrupt_replays_partial_pair_and_uses_fresh_confirmation_seeds(tune, args, monkeypatch):
    calls = []

    def play(players, color, seed, max_plies):
        depth, samples, candidate = players["candidate"]
        assert candidate == tune.propose(tune.DEFAULTS, 0)
        assert players["opponent"][2] == tune.DEFAULTS
        assert (depth, samples) == ((3, 2) if seed < 14 else (6, 4))
        calls.append((seed, color))
        if (seed, color) == (15, "black") and len(calls) == 12:
            raise InterruptedError()
        return {"outcome": "win"}

    monkeypatch.setattr(tune.arena, "play", play)
    with pytest.raises(InterruptedError):
        tune.run(args)
    interrupted = json.loads(args.state.read_text())
    assert interrupted["iteration"] == 0
    assert interrupted["incumbent"] == tune.DEFAULTS
    assert len(interrupted["pending"]["screen"]) == 4
    assert len(interrupted["pending"]["confirmation"]) == 1

    tune.run(args)
    completed = json.loads(args.state.read_text())
    assert calls[12:] == [(seed, color) for seed in range(15, 38) for color in ("white", "black")]
    assert "pending" not in completed and completed["iteration"] == 1
    assert completed["last_accepted"] == completed["history"][0]
    assert completed["incumbent"] == tune.propose(tune.DEFAULTS, 0)


def test_strong_screen_cannot_promote_without_confirmation(tune, args, monkeypatch):
    def play(players, color, seed, max_plies):
        return {"outcome": "win" if seed < 14 else "draw"}

    monkeypatch.setattr(tune.arena, "play", play)
    tune.run(args)
    state = json.loads(args.state.read_text())
    assert state["history"][0]["confirmation"]["games"]["draw"] == 48
    assert state["incumbent"] == tune.DEFAULTS
    assert "last_accepted" not in state


def test_tied_screens_skip_confirmation_and_bound_history(tune, args, monkeypatch):
    monkeypatch.setattr(tune.arena, "play", lambda *args: {"outcome": "draw"})
    args.iterations = 21
    tune.run(args)
    state = json.loads(args.state.read_text())
    assert state["iteration"] == 21 and len(state["history"]) == 20
    assert state["incumbent"] == tune.DEFAULTS
    assert all(item["confirmation"] is None for item in state["history"])
    assert state["history"][-1]["screen"]["seed"] == 10 + 20 * 28
    original = args.state.read_bytes()
    args.seed += 1
    with pytest.raises(ValueError, match="Incompatible"):
        tune.run(args)
    assert args.state.read_bytes() == original


def test_changing_source_or_engine_invalidates_experiment(tune, tmp_path, monkeypatch):
    game = tmp_path / "game.py"
    engine = tmp_path / "stockfish"
    game.write_text("version = 1")
    engine.write_bytes(b"local executable fixture")
    engine.chmod(0o700)
    monkeypatch.setitem(sys.modules, "kriegspiel", SimpleNamespace(__file__=str(game)))
    args = SimpleNamespace(stockfish=str(engine), seed=1, max_plies=400)
    initial = tune.experiment(args)
    assert initial == tune.experiment(args)
    game.write_text("version = 2")
    changed = tune.experiment(args)
    assert initial != changed
    engine.write_bytes(b"different executable fixture")
    assert changed != tune.experiment(args)


def test_scheduled_runs_do_not_overlap(tune, args):
    with args.state.with_suffix(".json.lock").open("a") as lock:
        tune.fcntl.flock(lock, tune.fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            tune.run(args)
    assert not args.state.exists()
