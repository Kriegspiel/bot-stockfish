"""Local, color-paired Kriegspiel matches. Only the referee sees the game object.

Install the optional arena extra. Each policy runs in a fresh interpreter so
two checkouts with identical Python package names cannot share any modules.
Output is JSON Lines, one record per game followed by the batch summary.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import sys
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import chess
import chess.engine

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent.parent if ROOT.parent.name == "_worktrees" else ROOT.parent
RULESETS = ("wild16", "cincinnati", "berkeley")
SPECIAL_MESSAGES = {
    "CHECK_RANK": "Check on rank",
    "CHECK_FILE": "Check on file",
    "CHECK_LONG_DIAGONAL": "Check on long diagonal",
    "CHECK_SHORT_DIAGONAL": "Check on short diagonal",
    "CHECK_KNIGHT": "Check by knight",
    "CHECK_DOUBLE": "Double check",
    "DRAW_TOOMANYREVERSIBLEMOVES": "Draw by too many reversible moves",
    "DRAW_STALEMATE": "Draw by stalemate",
    "DRAW_INSUFFICIENT": "Draw by insufficient material",
    "CHECKMATE_WHITE_WINS": "Checkmate — White wins",
    "CHECKMATE_BLACK_WINS": "Checkmate — Black wins",
}


class Referee:
    """Project the API's per-player scoresheets and permitted referee calls."""

    def __init__(self, ruleset="wild16"):
        from kriegspiel import KriegspielGame

        if ruleset not in RULESETS:
            raise ValueError(f"Unsupported arena ruleset: {ruleset}")
        self.game = KriegspielGame(ruleset=ruleset)
        # Only accepted chess moves advance move_number and the ply cap.
        # The API's ply_count also includes publicly visible rejections.
        self.public_attempts = 0
        self.plies = 0
        self.turns = {"white": [], "black": []}
        self.logs = {"white": [], "black": []}
        self.last_turn = {"white": 0, "black": 0}

    def _record(self, viewer, ply, kind, messages, uci=None):
        side = "white" if ply % 2 else "black"
        own = viewer == side
        prompt = "Move attempt" if own else "Opponent move"
        status = kind == "status"
        message = ("" if status else prompt + " — ") + " · ".join(messages)
        turns = self.turns[viewer]
        if len(turns) < (ply + 1) // 2:
            turns.append({"turn": len(turns) + 1, "white": [], "black": []})
        if not status:
            self.last_turn[viewer] = len(turns)
        turns[-1][side].append(
            {
                "kind": kind,
                "actor": "self" if own else "opponent",
                "prompt": None if status else prompt,
                "message": message,
                "messages": messages,
                "move_uci": uci if own else None,
                "question_type": None if status else "COMMON",
            }
        )
        self.logs[viewer].append(
            {
                "ply": ply,
                "announcement": message,
                "special_announcement": None,
                "capture_square": None,
                "timestamp": None,
            }
        )

    def state(self, game_id):
        side = chess.COLOR_NAMES[self.game.turn]
        board = self.game._build_players_board()
        turns = self.turns[side]
        return {
            "game_id": game_id,
            "state": "active",
            "rule_variant": self.game.ruleset_id,
            "your_color": side,
            "turn": side,
            "possible_actions": ["move"],
            "move_number": self.plies + 1,
            "ply_count": self.public_attempts,
            "your_fen": f"{board.board_fen()} {side[0]} - - 0 1",
            "allowed_moves": sorted(m.chess_move.uci() for m in self.game.possible_to_ask),
            "material_summary": asdict(self.game.public_material_summary),
            "referee_log": self.logs[side],
            "referee_turns": turns,
            "scoresheet": {"viewer_color": side, "last_move_number": self.last_turn[side], "turns": turns},
        }

    def attempt(self, uci):
        from kriegspiel.move import KriegspielMove, QuestionAnnouncement

        side = chess.COLOR_NAMES[self.game.turn]
        move = KriegspielMove(QuestionAnnouncement.COMMON, chess.Move.from_uci(uci))
        if move not in self.game.possible_to_ask:
            raise ValueError(f"{side} submitted an unavailable or repeated move: {uci}")
        answer = self.game.ask_for(move)
        special = answer.special_announcement.name
        checks = [check.name for check in (answer.check_1, answer.check_2) if check is not None]
        square = chess.square_name(answer.capture_at_square) if answer.capture_at_square is not None else None
        captured = answer.captured_piece_announcement.name if answer.captured_piece_announcement else None
        tries = answer.next_turn_pawn_tries
        has_capture = answer.next_turn_has_pawn_capture
        public = self.game._ruleset.should_record_opponent_answer(move, answer)
        if public:
            self.public_attempts += 1
        if not answer.move_done:
            for viewer in self.turns:
                if public or viewer == side:
                    self._record(viewer, self.plies + 1, "illegal_move", ["Illegal move"], uci)
        else:
            self.plies += 1
            messages = ["Move complete"]
            if square:
                label = f"{captured.title()} captured" if captured else "Capture done"
                messages = [f"{label} at {square.upper()}"]
            if special in SPECIAL_MESSAGES:
                messages.append(SPECIAL_MESSAGES[special])
                messages.extend(SPECIAL_MESSAGES[name] for name in checks)
            notice = None
            if tries is not None:
                notice = {0: "No pawn captures", 1: "1 pawn try"}.get(tries, f"{tries} pawn tries")
            elif has_capture is not None:
                notice = "Has pawn capture" if has_capture else "No pawn captures"
            for viewer in self.turns:
                self._record(viewer, self.plies, "capture" if square else "move", messages, uci)
                if notice:
                    self._record(viewer, self.plies + 1, "status", [notice])
        return {
            "move_done": answer.move_done,
            "announcement": answer.main_announcement.name,
            "checks": checks,
            "special_announcement": None if special == "NONE" else special,
            "capture_square": square,
            "captured_piece_announcement": captured,
            "next_turn_pawn_tries": tries,
            "next_turn_has_pawn_capture": has_capture,
            "next_turn_pawn_try_squares": None,
            "en_passant_announced": None,
            "promotion_announced": None,
            "dropped_piece_announcement": None,
            "turn": chess.COLOR_NAMES[self.game.turn],
            "game_over": self.game.game_over,
        }


def _simple_moves(bot, state, rng):
    priority = bot.priority_moves(state)
    yield from priority
    available = [m for m in state["allowed_moves"] if m not in priority]
    groups = dict(bot.piece_move_groups(available))
    while groups:
        yield from groups.pop(bot.choose_geometric_item(list(groups), rng=rng))


def darkboard_root(args):
    return (getattr(args, "darkboard_root", None) or WORKSPACE / "bot-darkboard-mcts").resolve()


def _darkboard_source(args):
    # Only run in the opponent process. A pinned checkout should use its
    # own priors and default weights even in a configured developer shell.
    if getattr(args, "darkboard_root", None):
        for name in list(os.environ):
            if name.startswith("DARKBOARD_"):
                del os.environ[name]
    return darkboard_root(args) / "src"


def _worker(conn, source, args, weights):
    # Only state and the answers to this player's own attempts cross the pipe.
    with conn, ExitStack() as stack:
        if source == "simple":
            sys.path.insert(0, str(WORKSPACE / "bot-simple-heuristics"))
            import bot
        elif source == "darkboard":
            src = _darkboard_source(args)
            sys.path.insert(0, str(src))
            from darkboard_mcts.api import serialize_belief
            from darkboard_mcts.belief import BeliefState
            from darkboard_mcts.evidence import restore_belief_snapshot
            from darkboard_mcts.mcts import MCTSConfig
            from darkboard_mcts.search import after_attempt, ranked_actions

            if Path(sys.modules["darkboard_mcts.search"].__file__).resolve() != src / "darkboard_mcts" / "search.py":
                raise ImportError(f"Unexpected Darkboard import outside {src}")
        elif source != "random":
            src = Path(source).resolve() / "src"
            sys.path.insert(0, str(src))
            from stockfish_bot.belief import (
                BeliefState,
                apply_move_result_evidence,
                restore_belief_snapshot,
                serialize_belief,
            )
            from stockfish_bot.policy import StockfishConfig, ranked_actions_with_engine

            if Path(sys.modules["stockfish_bot.policy"].__file__).resolve() != src / "stockfish_bot" / "policy.py":
                raise ImportError(f"Unexpected policy import outside {src}")
            overrides = {}
            if weights is not None:
                # Older checkouts have no Weights class. Only the offline tuner needs it.
                from stockfish_bot.policy import Weights

                overrides["weights"] = Weights(**weights)
            engine = chess.engine.SimpleEngine.popen_uci(args.stockfish)
            stack.callback(engine.quit)
            engine.configure({"Threads": 1})
        conn.send("ready")
        snapshot = None
        runtime_seeds = getattr(args, "runtime_seeds", False)
        while request := conn.recv():
            state, seed = request
            if state.get("move_number", state["ply_count"] + 1) <= 2:
                snapshot = None
            if source in ("random", "simple"):
                rng = random.Random(seed)
                if source == "simple":
                    actions = _simple_moves(bot, state, rng)
                else:
                    actions = list(state["allowed_moves"])
                    rng.shuffle(actions)
            else:
                belief = restore_belief_snapshot(BeliefState.from_api_state(state), snapshot)
                if source == "darkboard":
                    config = MCTSConfig(time_budget_seconds=args.darkboard_seconds)
                    if not runtime_seeds:
                        config = replace(config, seed=seed)
                    actions = ranked_actions(belief, config=config)
                else:
                    # Production starts a cold engine each turn. Avoid process startup
                    # during benchmarks without transferring search history.
                    engine.configure({"Clear Hash": None})
                    config = StockfishConfig(
                        random_seed=None if runtime_seeds else seed,
                        depth=args.depth,
                        sample_count=args.samples,
                        time_limit_seconds=args.time_limit,
                        multipv=args.multipv,
                        **overrides,
                    )
                    actions = ranked_actions_with_engine(belief, engine=engine, config=config)
            remaining = iter(actions)
            while True:
                uci = next(remaining, None)
                if uci is None:
                    raise RuntimeError(f"{source} exhausted its ranked attempts without a legal move")
                conn.send(uci)
                reply = conn.recv()
                if source == "darkboard":
                    belief = after_attempt(belief, uci, reply)
                    if not reply["move_done"]:
                        remaining = iter(ranked_actions(belief, config=config))
                elif source not in ("random", "simple"):
                    belief = apply_move_result_evidence(belief, uci=uci, result=reply)
                if reply["move_done"]:
                    if source not in ("random", "simple"):
                        snapshot = serialize_belief(belief)
                    break


@contextmanager
def player(source, args, *, weights=None):
    paths = {
        "simple": WORKSPACE / "bot-simple-heuristics" / "bot.py",
        "darkboard": darkboard_root(args) / "src" / "darkboard_mcts" / "search.py",
    }
    path = paths.get(source, Path(source) / "src" / "stockfish_bot" / "policy.py")
    if source != "random" and not path.is_file():
        raise FileNotFoundError(f"Missing local policy {path}")
    context = multiprocessing.get_context("spawn")
    conn, child = context.Pipe()
    worker = context.Process(target=_worker, args=(child, source, args, weights))
    worker.start()
    child.close()
    try:
        if conn.recv() != "ready":
            raise RuntimeError("player failed to start")
        yield conn
        conn.send(None)
    finally:
        conn.close()
        worker.join(timeout=5)
        if worker.is_alive():
            worker.terminate()
            worker.join()
    if worker.exitcode:
        raise RuntimeError(f"{source} exited with code {worker.exitcode}")


def play(players, candidate_color, seed, max_plies, *, moves=False, ruleset="wild16"):
    referee = Referee(ruleset)
    retries = Counter(candidate=0, opponent=0)
    elapsed = Counter(candidate=0.0, opponent=0.0)
    history = []
    outcome, reason = "capped", "max_plies"
    for ply in range(max_plies):
        state = referee.state(f"arena-{seed}")
        who = "candidate" if state["turn"] == candidate_color else "opponent"
        conn = players[who]
        attempts = []
        started = time.perf_counter()
        conn.send((state, random.Random(f"{seed}-{ply}").getrandbits(64)))
        while True:
            uci = conn.recv()
            elapsed[who] += time.perf_counter() - started
            attempts.append(uci)
            reply = referee.attempt(uci)
            started = time.perf_counter()
            conn.send(reply)
            if reply["move_done"]:
                break
            retries[who] += 1
        if moves:
            history.append(attempts)
        if reply["game_over"]:
            reason = reply["special_announcement"]
            if reason.startswith("CHECKMATE_"):
                outcome = "win" if who == "candidate" else "loss"
            elif reason.startswith("DRAW_"):
                outcome = "draw"
            else:
                raise ValueError(f"unknown terminal result: {reason}")
            break
    return {
        "seed": seed,
        "ruleset": ruleset,
        "candidate_color": candidate_color,
        "outcome": outcome,
        "reason": reason,
        "plies": referee.plies,
        "retries": retries,
        "seconds": elapsed,
        **({"attempts_by_ply": history} if moves else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ruleset", choices=RULESETS, default="wild16")
    parser.add_argument("--candidate", default=str(ROOT), help="bot-stockfish checkout, random, simple, or darkboard")
    parser.add_argument("--opponent", default="random", help="bot-stockfish checkout, random, simple, or darkboard")
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-plies", type=int, default=400)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--multipv", type=int, default=8)
    parser.add_argument("--time-limit", type=float, default=0.0, help="seconds per sample, zero for fixed depth")
    parser.add_argument("--darkboard-root", type=Path, help="local bot-darkboard-mcts checkout")
    parser.add_argument("--darkboard-seconds", type=float, default=0.1)
    parser.add_argument(
        "--runtime-seeds",
        action="store_true",
        help="use the Stockfish game-state seed and Darkboard's default seed instead of per-ply seeds",
    )
    parser.add_argument("--stockfish", default="stockfish", help="local Stockfish UCI executable")
    parser.add_argument("--moves", action="store_true", help="include attempts grouped by ply, accepted move last")
    args = parser.parse_args()
    if min(args.pairs, args.max_plies, args.depth, args.samples, args.multipv) < 1:
        parser.error("counts and depth must be positive")
    if args.time_limit < 0 or args.darkboard_seconds < 0:
        parser.error("time limits must be nonnegative")
    outcomes = Counter(win=0, loss=0, draw=0, capped=0)
    with player(args.candidate, args) as candidate, player(args.opponent, args) as opponent:
        for seed in range(args.seed, args.seed + args.pairs):
            for color in ("white", "black"):
                game = play(
                    {"candidate": candidate, "opponent": opponent},
                    color,
                    seed,
                    args.max_plies,
                    moves=args.moves,
                    ruleset=args.ruleset,
                )
                print(json.dumps(game), flush=True)
                outcomes[game["outcome"]] += 1
    summary = {"outcomes": outcomes, "completed": outcomes.total() - outcomes["capped"], "config": vars(args)}
    print(json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
