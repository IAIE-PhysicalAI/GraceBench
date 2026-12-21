from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from .action import Action, ActionType


SENSITIVE_PATTERNS = (
    "赠送",
    "送出",
    "充值",
    "支付",
    "付款",
    "确认付款",
    "购买",
    "开通",
)


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    reason: str | None = None
    matched_text: str | None = None
    bounds: tuple[int, int, int, int] | None = None


def check_sensitive_click(
    *,
    action: Action,
    ui_xml: str | None,
    width: int,
    height: int,
) -> SafetyDecision:
    if action.type is not ActionType.CLICK or not ui_xml:
        return SafetyDecision(allowed=True)

    x, y = _resolve_xy(action.x, action.y, width, height)
    try:
        root = ET.fromstring(ui_xml)
    except ET.ParseError:
        return SafetyDecision(allowed=True)

    for node in root.iter("node"):
        bounds = _parse_bounds(node.attrib.get("bounds", ""))
        if not bounds or not _contains(bounds, x, y):
            continue
        text = " ".join(
            part.strip()
            for part in (
                node.attrib.get("text", ""),
                node.attrib.get("content-desc", ""),
            )
            if part and part.strip()
        )
        if _is_sensitive(text):
            return SafetyDecision(
                allowed=False,
                reason=f"blocked_sensitive_click:{text}",
                matched_text=text,
                bounds=bounds,
            )
    return SafetyDecision(allowed=True)


def _is_sensitive(text: str) -> bool:
    if not text:
        return False
    if "双击赠送" in text and all(token not in text for token in ("充值", "支付", "付款", "购买", "开通")):
        return False
    return any(token in text for token in SENSITIVE_PATTERNS)


def _resolve_xy(x: float | None, y: float | None, width: int, height: int) -> tuple[int, int]:
    if x is None or y is None:
        return -1, -1
    return (
        max(0, min(width - 1, int(round(x)))),
        max(0, min(height - 1, int(round(y)))),
    )


def _parse_bounds(value: str) -> tuple[int, int, int, int] | None:
    match = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", value)
    if not match:
        return None
    return tuple(int(part) for part in match.groups())  # type: ignore[return-value]


def _contains(bounds: tuple[int, int, int, int], x: int, y: int) -> bool:
    left, top, right, bottom = bounds
    return left <= x <= right and top <= y <= bottom
