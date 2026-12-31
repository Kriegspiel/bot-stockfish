"""Offline Kriegspiel coordinate search. Only the local experiment file changes.

Each iteration screens one perturbation and tests promising candidates on
fresh seeds. The sign test applies to one confirmation batch. Repeated
exploration does not establish a platform rating or a global optimum.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shutil
import sys
from collections import Counter
from dataclasses import asdict
from math import comb
from pathlib import Path

import arena

sys.path.insert(0, str(arena.ROOT / "src"))
from stockfish_bot.checkpoints import read_object, write_object
from stockfish_bot.policy import Weights

DEFAULTS = asdict(Weights())
SCREEN = 4
CONFIRM = 24
DARKBOARD_PAIRS = 8
POINTS = {"win": 1, "draw": 0.5, "loss": 0, "capped": 0}


def propose(incumbent, iteration):
    """Try each coordinate in both directions, bounded relative to its default."""
    cycle, index = divmod(iteration, len(DEFAULTS))
    key = list(DEFAULTS)[index]
    base = DEFAULTS[key]
    current = incumbent[key]
    increase = cycle % 2 == 0
    if current == 2 * base or current == base / 2:
        increase = current == base / 2
    trial = current * (1.2 if increase else 0.8)
    return {**incumbent, key: min(2 * base, max(base / 2, trial))}


def summarize(pairs):
    """Score color pairs. A cap earns zero points for the challenger as a lower bound."""
    counts = Counter({outcome: 0 for outcome in POINTS})
    margins = []
    for white, black in pairs:
        counts.update((white, black))
        margins.append(POINTS[white] + POINTS[black] - 1)
    won = sum(x > 0 for x in margins)
    lost = sum(x < 0 for x in margins)
    n = won + lost
    return {
        "games": counts,
        "margin": sum(margins),
        "pairs_won": won,
        "pairs_lost": lost,
        "sign_p": sum(comb(n, k) for k in range(won, n + 1)) / 2**n,
    }


def confirmed(result):
    return result["margin"] > 0 and result["pairs_won"] + result["pairs_lost"] >= 10 and result["sign_p"] <= 0.01


def experiment(args):
    """Reject stale results even if the checkout changed without a version bump."""
    import kriegspiel

    executable = shutil.which(args.stockfish)
    if not executable:
        raise FileNotFoundError(args.stockfish)
    files = [Path(__file__), Path(arena.__file__), Path(executable)]
    for directory in (arena.ROOT / "src" / "stockfish_bot", Path(kriegspiel.__file__).parent):
        files.extend(sorted(directory.glob("*.py")))
    if getattr(args, "darkboard_root", None):
        root = arena.darkboard_root(args)
        src = root / "src" / "darkboard_mcts"
        if not (src / "search.py").is_file():
            raise FileNotFoundError(src / "search.py")
        files.extend(sorted(src.glob("*.py")))
        if (root / "priors.json").exists():
            files.append(root / "priors.json")
    digest = hashlib.sha256()
    for path in files:
        with path.open("rb") as handle:
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    return {
        "sources": digest.hexdigest(),
        "python": sys.version.split()[0],
        "chess": arena.chess.__version__,
        "seed": args.seed,
        "ruleset": args.ruleset,
        "max_plies": args.max_plies,
    }


def batch(args, state, stage, seed, count, depth, samples):
    pending = state["pending"]
    pairs = pending[stage]
    if len(pairs) > count:
        raise ValueError("Too many saved pairs for this stage")
    against_darkboard = stage == "darkboard"
    config = argparse.Namespace(
        stockfish=args.stockfish,
        depth=depth,
        samples=samples,
        multipv=8,
        time_limit=0.05 if against_darkboard else 0,
        darkboard_seconds=1.0,
        darkboard_root=getattr(args, "darkboard_root", None),
        runtime_seeds=against_darkboard,
    )
    if len(pairs) < count:
        opponent = (
            arena.player("darkboard", config)
            if against_darkboard
            else arena.player(arena.ROOT, config, weights=state["incumbent"])
        )
        with arena.player(arena.ROOT, config, weights=pending["candidate"]) as challenger, opponent as rival:
            players = {"candidate": challenger, "opponent": rival}
            for pair_seed in range(seed + len(pairs), seed + count):
                pair = [
                    arena.play(players, color, pair_seed, args.max_plies, ruleset=args.ruleset)["outcome"]
                    for color in ("white", "black")
                ]
                pairs.append(pair)
                write_object(args.state, state)
    return {"seed": seed, "pairs": pairs, **summarize(pairs)}


def step(args, state):
    iteration = state["iteration"]
    gate = bool(getattr(args, "darkboard_root", None))
    seed = args.seed + iteration * (SCREEN + CONFIRM + (DARKBOARD_PAIRS if gate else 0))
    candidate = propose(state["incumbent"], iteration)
    if "pending" not in state:
        state["pending"] = {"candidate": candidate, "screen": [], "confirmation": [], "darkboard": []}
        write_object(args.state, state)
    elif state["pending"]["candidate"] != candidate:
        raise ValueError("Saved challenger does not match the next perturbation")

    screen = batch(args, state, "screen", seed, SCREEN, 3, 2)
    confirmation = None
    if screen["margin"] > 0 and screen["pairs_won"] > screen["pairs_lost"]:
        confirmation = batch(args, state, "confirmation", seed + SCREEN, CONFIRM, 6, 4)

    accepted = confirmation is not None and confirmed(confirmation)
    darkboard = None
    if accepted and gate:
        darkboard = batch(args, state, "darkboard", seed + SCREEN + CONFIRM, DARKBOARD_PAIRS, 6, 4)
        # Count only outright wins. A strong result as White cannot mask
        # poor play as Black, and an unfinished game never earns a win.
        accepted = all(sum(pair[seat] == "win" for pair in darkboard["pairs"]) >= 6 for seat in (0, 1))
    result = {
        "iteration": iteration,
        "incumbent": state["incumbent"],
        "candidate": candidate,
        "screen": screen,
        "confirmation": confirmation,
        "darkboard": darkboard,
        "accepted": accepted,
    }
    if accepted:
        state["incumbent"] = candidate
        state["last_accepted"] = result
    del state["pending"]
    state["iteration"] += 1
    state["history"] = (state["history"] + [result])[-20:]
    write_object(args.state, state)
    return result


def run(args):
    args.state.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with args.state.with_name(args.state.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = experiment(args)
        if args.state.exists():
            state = read_object(args.state)
            if state.get("experiment") != settings:
                raise ValueError("Incompatible tuning state. Use a new --state for changed sources or settings.")
            weights = state["incumbent"]
            if set(weights) != set(DEFAULTS) or not all(
                base / 2 <= weights[key] <= 2 * base for key, base in DEFAULTS.items()
            ):
                raise ValueError("Saved weights are outside the tuning range")
        else:
            state = {"experiment": settings, "iteration": 0, "incumbent": DEFAULTS, "history": []}
        for _ in range(args.iterations):
            print(json.dumps(step(args, state)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ruleset", choices=arena.RULESETS, default="wild16")
    parser.add_argument("--state", type=Path, required=True, help="dedicated local tuning JSON, resumed if present")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-plies", type=int, default=400)
    parser.add_argument(
        "--darkboard-root", type=Path, help="require six wins per color in eight pairs against this local checkout"
    )
    parser.add_argument("--stockfish", default="stockfish")
    args = parser.parse_args()
    if args.iterations < 1 or args.max_plies < 1:
        parser.error("iterations and max-plies must be positive")
    run(args)


if __name__ == "__main__":
    main()
