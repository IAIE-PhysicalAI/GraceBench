from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any


def extract_ui_elements(ui_xml: str | None, limit: int = 80) -> list[dict[str, Any]]:
    if not ui_xml:
        return []
    try:
        root = ET.fromstring(ui_xml)
    except ET.ParseError:
        return []

    elements: list[dict[str, Any]] = []
    for node in root.iter("node"):
        text = node.attrib.get("text", "").strip()
        content_desc = node.attrib.get("content-desc", "").strip()
        label = text or content_desc
        if not label:
            continue
        bounds = _parse_bounds(node.attrib.get("bounds", ""))
        if not bounds:
            continue
        elements.append(
            {
                "label": label,
                "text": text,
                "content_desc": content_desc,
                "bounds": bounds,
                "center": [
                    round((bounds[0] + bounds[2]) / 2),
                    round((bounds[1] + bounds[3]) / 2),
                ],
                "selected": node.attrib.get("selected") == "true",
                "clickable": node.attrib.get("clickable") == "true",
                "class": node.attrib.get("class", ""),
            }
        )
        if len(elements) >= limit:
            break
    return elements


def _parse_bounds(value: str) -> list[int] | None:
    match = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", value)
    if not match:
        return None
    return [int(part) for part in match.groups()]
