from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from enum import Enum
from typing import Any


class ActionParseError(ValueError):
    """Raised when an agent response cannot be converted to an action."""


class ActionType(str, Enum):
    CLICK = "CLICK"
    SWIPE = "SWIPE"
    TYPE = "TYPE"
    ENTER = "ENTER"
    BACK = "BACK"
    WAIT = "WAIT"
    COMPLETE = "COMPLETE"


@dataclass(frozen=True)
class Action:
    type: ActionType
    coordinate_space: str | None = None
    x: float | None = None
    y: float | None = None
    start_x: float | None = None
    start_y: float | None = None
    end_x: float | None = None
    end_y: float | None = None
    text: str | None = None
    duration_ms: int | None = None
    seconds: float | None = None
    reason: str | None = None
    raw: Any | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "coordinate_space": self.coordinate_space,
            "x": self.x,
            "y": self.y,
            "start_x": self.start_x,
            "start_y": self.start_y,
            "end_x": self.end_x,
            "end_y": self.end_y,
            "text": self.text,
            "duration_ms": self.duration_ms,
            "seconds": self.seconds,
            "reason": self.reason,
        }


def parse_action(response: str | dict[str, Any] | Action) -> Action:
    """Parse an agent response into a normalized action object."""
    if isinstance(response, Action):
        return response
    if isinstance(response, dict):
        return _parse_dict(response)

    text = _clean_response(response)
    if not text:
        raise ActionParseError("Empty agent response.")

    parsed_json = _try_parse_json(text)
    if parsed_json is not None:
        return _parse_dict(parsed_json)

    return _parse_text(text)


def _clean_response(response: str) -> str:
    text = response.strip()
    fenced = re.search(r"```(?:json|text)?\s*(.*?)```", text, flags=re.I | re.S)
    if fenced:
        return fenced.group(1).strip()
    return text


def _try_parse_json(text: str) -> dict[str, Any] | None:
    candidates = [text]
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match and match.group(0) != text:
        candidates.append(match.group(0))

    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
        raise ActionParseError("JSON action must be an object.")
    return None


def _action_type(value: Any) -> ActionType:
    if value is None:
        raise ActionParseError("Missing action type.")
    name = str(value).strip().upper()
    aliases = {
        "CLICK": "CLICK",
        "TAP": "CLICK",
        "SWIPE": "SWIPE",
        "DRAG": "SWIPE",
        "TYPE": "TYPE",
        "TEXT": "TYPE",
        "INPUT_TEXT": "TYPE",
        "ENTER": "ENTER",
        "PRESS_ENTER": "ENTER",
        "BACK": "BACK",
        "WAIT": "WAIT",
        "SLEEP": "WAIT",
        "DONE": "COMPLETE",
        "FINISH": "COMPLETE",
        "COMPLETE": "COMPLETE",
        "HOME": "HOME",
    }
    resolved = aliases.get(name)
    if resolved == "HOME":
        raise ActionParseError("HOME is not supported in this single-app environment.")
    if not resolved:
        raise ActionParseError(f"Unsupported action type: {value!r}.")
    return ActionType(resolved)


def _parse_dict(data: dict[str, Any]) -> Action:
    action = _action_type(
        data.get("action")
        or data.get("type")
        or data.get("action_type")
        or data.get("name")
    )

    if action is ActionType.CLICK:
        coordinate_space = _pixel_coordinate_space(data)
        x, y = _extract_click_xy(data)
        return Action(
            type=action,
            coordinate_space=coordinate_space,
            x=x,
            y=y,
            raw=data,
        )

    if action is ActionType.SWIPE:
        coordinate_space = _pixel_coordinate_space(data)
        start_x, start_y, end_x, end_y = _extract_swipe_xy(data)
        return Action(
            type=action,
            coordinate_space=coordinate_space,
            start_x=start_x,
            start_y=start_y,
            end_x=end_x,
            end_y=end_y,
            duration_ms=_optional_int(data, "duration_ms", "duration"),
            raw=data,
        )

    if action is ActionType.TYPE:
        text = data.get("text")
        if text is None:
            text = data.get("content") or data.get("value")
        if text is None:
            raise ActionParseError("TYPE action requires a text field.")
        return Action(type=action, text=str(text), raw=data)

    if action is ActionType.WAIT:
        seconds = data.get("seconds", data.get("sec", data.get("time", 2)))
        return Action(type=action, seconds=_to_float(seconds, "seconds"), raw=data)

    if action is ActionType.COMPLETE:
        reason = data.get("reason") or data.get("message")
        return Action(type=action, reason=str(reason) if reason else None, raw=data)

    return Action(type=action, raw=data)


def _pixel_coordinate_space(data: dict[str, Any]) -> str:
    raw_coordinate_space = data.get("coordinate_space")
    if raw_coordinate_space is None:
        raise ActionParseError("Missing coordinate_space; expected 'pixel'.")
    coordinate_space = str(raw_coordinate_space).strip().lower()
    if coordinate_space != "pixel":
        raise ActionParseError(
            f"Unsupported coordinate_space: {coordinate_space!r}; expected 'pixel'."
        )
    return coordinate_space


def _extract_click_xy(data: dict[str, Any]) -> tuple[float, float]:
    if "touch_point" in data:
        y, x = _point(data["touch_point"], "touch_point")
        return x, y
    if "point" in data:
        x, y = _point(data["point"], "point")
        return x, y
    return (
        _pixel_coordinate(data.get("x"), "x"),
        _pixel_coordinate(data.get("y"), "y"),
    )


def _extract_swipe_xy(data: dict[str, Any]) -> tuple[float, float, float, float]:
    if "touch_point" in data and "lift_point" in data:
        start_y, start_x = _point(data["touch_point"], "touch_point")
        end_y, end_x = _point(data["lift_point"], "lift_point")
        return start_x, start_y, end_x, end_y

    if "start" in data and "end" in data:
        start_x, start_y = _point(data["start"], "start")
        end_x, end_y = _point(data["end"], "end")
        return start_x, start_y, end_x, end_y

    start_x = data.get("start_x", data.get("x1"))
    start_y = data.get("start_y", data.get("y1"))
    end_x = data.get("end_x", data.get("x2"))
    end_y = data.get("end_y", data.get("y2"))
    return (
        _pixel_coordinate(start_x, "start_x"),
        _pixel_coordinate(start_y, "start_y"),
        _pixel_coordinate(end_x, "end_x"),
        _pixel_coordinate(end_y, "end_y"),
    )


def _optional_int(data: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        if data.get(key) is not None:
            return int(data[key])
    return None


def _point(value: Any, field_name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ActionParseError(f"{field_name} must be a two-item list.")
    return (
        _pixel_coordinate(value[0], field_name),
        _pixel_coordinate(value[1], field_name),
    )


def _pixel_coordinate(value: Any, field_name: str) -> float:
    coordinate = _to_float(value, field_name)
    if not coordinate.is_integer():
        raise ActionParseError(
            f"{field_name} must be an integer pixel coordinate, got {value!r}."
        )
    return coordinate


def _to_float(value: Any, field_name: str) -> float:
    if value is None:
        raise ActionParseError(f"Missing {field_name}.")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ActionParseError(f"Invalid {field_name}: {value!r}.") from exc


def _parse_text(text: str) -> Action:
    command_text = _strip_label_prefix(text)
    match = re.match(r"^\s*([A-Za-z_]+)\s*(?:\((.*)\)|\s+(.*))?\s*$", command_text, flags=re.S)
    if not match:
        raise ActionParseError(f"Could not parse action: {text!r}.")

    action = _action_type(match.group(1))
    args_text = (match.group(2) if match.group(2) is not None else match.group(3)) or ""
    args = _split_args(args_text)

    if action is ActionType.CLICK:
        if len(args) != 2:
            raise ActionParseError("CLICK requires x and y.")
        return Action(
            type=action,
            coordinate_space="pixel",
            x=_pixel_coordinate(args[0], "x"),
            y=_pixel_coordinate(args[1], "y"),
            raw=text,
        )

    if action is ActionType.SWIPE:
        if len(args) not in (4, 5):
            raise ActionParseError("SWIPE requires x1, y1, x2, y2 and optional duration_ms.")
        duration = int(float(args[4])) if len(args) == 5 else None
        return Action(
            type=action,
            coordinate_space="pixel",
            start_x=_pixel_coordinate(args[0], "start_x"),
            start_y=_pixel_coordinate(args[1], "start_y"),
            end_x=_pixel_coordinate(args[2], "end_x"),
            end_y=_pixel_coordinate(args[3], "end_y"),
            duration_ms=duration,
            raw=text,
        )

    if action is ActionType.TYPE:
        if not args_text.strip():
            raise ActionParseError("TYPE requires text.")
        typed = args[0] if len(args) == 1 else " ".join(args)
        return Action(type=action, text=typed, raw=text)

    if action is ActionType.WAIT:
        seconds = _to_float(args[0], "seconds") if args else 2.0
        return Action(type=action, seconds=seconds, raw=text)

    if action is ActionType.COMPLETE:
        reason = " ".join(args) if args else None
        return Action(type=action, reason=reason, raw=text)

    if args:
        raise ActionParseError(f"{action.value} does not take arguments.")
    return Action(type=action, raw=text)


def _strip_label_prefix(text: str) -> str:
    patterns = [
        r"^\s*(?:next\s+)?action\s*[:：]\s*",
        r"^\s*operation\s*[:：]\s*",
    ]
    cleaned = text.strip()
    for pattern in patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.I)
    return cleaned.strip()


def _split_args(args_text: str) -> list[str]:
    args_text = args_text.strip()
    if not args_text:
        return []
    if "," in args_text:
        lexer = shlex.shlex(args_text, posix=True)
        lexer.whitespace = ","
        lexer.whitespace_split = True
        lexer.commenters = ""
        return [part.strip() for part in lexer if part.strip()]
    return shlex.split(args_text)
