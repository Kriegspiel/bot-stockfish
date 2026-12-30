"""Read only the Wild 16 referee's player projection, once per visible event."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import chess

_DIRECTIONS = {
    "check on rank": "CHECK_RANK",
    "check on file": "CHECK_FILE",
    "check on long diagonal": "CHECK_LONG_DIAGONAL",
    "check on short diagonal": "CHECK_SHORT_DIAGONAL",
    "check by knight": "CHECK_KNIGHT",
}
_CAPTURE = re.compile(r"(?:(pawn|piece) )?captur(?:ed|e done|e) at ([a-h][1-8])\b")
_TRIES = re.compile(r"(\d+) pawn (?:try|tries)\b")


@dataclass(frozen=True, slots=True)
class Event:
    ours: bool
    uci: str | None = None
    move_done: bool = True
    checks: tuple[str, ...] = ()
    capture_square: chess.Square | None = None
    captured_kind: str | None = None
    pawn_tries: int | None = None  # The next side's count, after this move.


def check_direction(attacker: chess.Square, king: chess.Square) -> str | None:
    df = chess.square_file(attacker) - chess.square_file(king)
    dr = chess.square_rank(attacker) - chess.square_rank(king)
    if df == dr == 0:
        return None
    if not df:
        return "CHECK_FILE"
    if not dr:
        return "CHECK_RANK"
    if abs(df) == abs(dr):
        # The two named diagonals depend on the checked king's quadrant.
        same_half = (chess.square_file(king) < 4) == (chess.square_rank(king) < 4)
        return "CHECK_LONG_DIAGONAL" if (df == dr) == same_half else "CHECK_SHORT_DIAGONAL"
    return "CHECK_KNIGHT" if abs(df * dr) == 2 else None


def _rows(state: Mapping[str, Any]):
    sheet = state.get("scoresheet")
    turns = state.get("referee_turns") or (sheet.get("turns") if isinstance(sheet, dict) else None)
    if isinstance(turns, list) and turns:
        for turn in turns:
            if isinstance(turn, dict):
                for side in ("white", "black"):
                    for row in turn.get(side) or ():
                        if isinstance(row, dict):
                            yield row, side
        return

    # Older replays may only have the flattened log or raw move results.
    for row in state.get("referee_log") or ():
        if isinstance(row, dict):
            side = row.get("color")
            if not side and isinstance(row.get("ply"), int):
                side = "white" if row["ply"] % 2 else "black"
            yield row, side


def read_events(state: Mapping[str, Any], viewer: str) -> tuple[Event, ...]:
    events: list[Event] = []
    for row, side in _rows(state):
        message = row.get("message") or row.get("announcement") or " ".join(map(str, row.get("messages") or ()))
        text = str(message).lower()
        hint = _TRIES.search(text)
        if row.get("kind") == "status" or hint or text == "no pawn captures":
            count = int(hint[1]) if hint else 0 if "no pawn captures" in text else None
            if events and events[-1].move_done and count is not None:
                events[-1] = replace(events[-1], pawn_tries=count)
            continue

        actor = row.get("actor")
        if actor in ("self", "opponent"):
            ours = actor == "self"
        elif side in ("white", "black"):
            ours = side == viewer
        elif text.startswith(("move attempt", "opponent move")):
            ours = text.startswith("move attempt")
        else:
            continue
        uci = row.get("move_uci") or row.get("uci")
        match = _CAPTURE.search(text)
        square = str(row.get("capture_square") or (match[2] if match else "")).lower()
        kind = row.get("captured_piece_announcement") or (match[1] if match else None)
        checks = tuple(code for code in row.get("checks") or () if code in _DIRECTIONS.values())
        if not checks:
            checks = tuple(code for phrase, code in _DIRECTIONS.items() for _ in range(text.count(phrase)))
        special = row.get("special_announcement")
        if not checks and special in _DIRECTIONS.values():
            checks = (special,)
        if not checks and (special == "CHECK_DOUBLE" or "double check" in text):
            checks = ("CHECK_DOUBLE",)
        count = row.get("next_turn_pawn_tries")
        illegal = row.get("kind") == "illegal_move" or "illegal move" in text or text == "illegal_move"
        events.append(
            Event(
                ours=ours,
                uci=uci if ours and isinstance(uci, str) else None,
                move_done=bool(row.get("move_done", not illegal)),
                checks=checks,
                capture_square=chess.parse_square(square) if square in chess.SQUARE_NAMES else None,
                captured_kind=str(kind).upper() if kind else None,
                pawn_tries=count if type(count) is int and count >= 0 else None,
            )
        )
    return tuple(events)
