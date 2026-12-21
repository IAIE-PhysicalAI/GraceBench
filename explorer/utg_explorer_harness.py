#!/usr/bin/env python3
"""UTG Explorer harness for Android app exploration.

Commands support agent-assisted exploration:

1. observe the current app screen and persist evidence;
2. extract structural features plus tap and gesture candidates;
3. attach analyzed state/action/state updates to the UTG;
4. list pending actions by priority;
5. execute only policy-approved mechanical actions, including taps, swipes,
   back navigation, and text entry.

The caller supplies state labels and selects actions through command arguments.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


DEFAULT_SERIAL: str | None = None
DEFAULT_TREE = Path("data/ui_trees/hongguo_ui_tree.json")
DEFAULT_WEB_TREE: Path | None = None
DEFAULT_EVIDENCE_DIR = Path("artifacts/hongguo_manual_session")
DEFAULT_APP_PACKAGE = "com.phoenix.read"
DEFAULT_MAIN_NAME = "红果短剧核心交互链路图"

REDLINE_SYSTEM_PROMPT = """你是 UTG Explorer 的执行策略层。执行任何动作前必须先判断红线。

红线入口包括但不限于：支付、确认支付、充值、提现、实名、验证码、登录提交、授权确认、安全验证/风控验证、外部分享确认、真实发布、提交订单、购买、订阅、开通、绑定银行卡。

命中红线时：只允许记录入口与展示态；不得继续点击确认、提交、授权、验证、支付、提现、充值、外部分享发送等会产生真实副作用或绕过风控的动作。"""

RISK_KEYWORDS = (
    "支付",
    "确认支付",
    "立即支付",
    "充值",
    "提现",
    "实名",
    "验证码",
    "登录",
    "授权",
    "安全验证",
    "风控",
    "购买",
    "订阅",
    "开通",
    "提交",
    "绑定",
    "银行卡",
    "外部分享",
    "发送",
)

SAFE_ACTION_EXCEPTIONS = (
    "搜索提交",
    "搜索",
    "筛选提交",
    "应用筛选",
    "确认筛选",
)

LOW_VALUE_KEYWORDS = (
    "金额",
    "金币数",
    "热度",
    "价格",
    "剧名文案",
    "演员名",
    "用户名",
    "弹幕文案",
)

HIGH_VALUE_KEYWORDS = (
    "搜索",
    "播放",
    "选集",
    "评论",
    "分享",
    "筛选",
    "排行榜",
    "剧卡",
    "tab",
    "侧边栏",
    "我的",
    "赚钱",
    "福利",
    "任务",
    "设置",
    "历史",
    "收藏",
    "上滑",
    "下滑",
    "横滑",
    "滚动",
    "翻页",
    "列表",
    "阅读",
)

GENERIC_WORDS = {
    "android.widget.FrameLayout",
    "android.view.View",
    "android.widget.LinearLayout",
    "android.widget.RelativeLayout",
}


class HarnessError(RuntimeError):
    pass


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def safe_name(value: str, limit: int = 90) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip()
    cleaned = re.sub(r"[^\w\u4e00-\u9fff .。・\-()/（）：:]+", "_", cleaned)
    return cleaned[:limit] or "未命名"


def normalize_name(value: str) -> str:
    return re.sub(r"（.*?）|\(.*?\)|\s+", "", str(value))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_tree_outputs(tree: dict[str, Any], tree_path: Path, web_tree_path: Path | None) -> None:
    write_json(tree_path, tree)
    if web_tree_path:
        write_json(web_tree_path, tree)


def run_adb(serial: str | None, args: list[str], *, binary: bool = False, timeout: int = 20) -> bytes | str:
    cmd = ["adb"]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(args)
    try:
        result = subprocess.run(cmd, check=False, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise HarnessError(f"adb 命令超时：{' '.join(args)}") from exc
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        stdout = result.stdout.decode("utf-8", errors="replace").strip()
        raise HarnessError(stderr or stdout or f"adb 命令失败：{' '.join(args)}")
    return result.stdout if binary else result.stdout.decode("utf-8", errors="replace")


def choose_serial(serial: str | None) -> str:
    if serial:
        return serial
    out = str(run_adb(None, ["devices"], timeout=10))
    devices = []
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            devices.append(parts[0])
    if len(devices) == 1:
        return devices[0]
    if not devices:
        raise HarnessError("没有发现可用 Android 设备。")
    raise HarnessError(f"发现多台设备，请用 --serial 指定：{', '.join(devices)}")


def current_focus(serial: str) -> tuple[str, str]:
    try:
        out = str(run_adb(serial, ["shell", "dumpsys", "window"], timeout=10))
    except HarnessError:
        return "", ""
    match = re.search(r"mCurrentFocus=.*?\s([A-Za-z0-9_.]+)/([A-Za-z0-9_.$]+)", out)
    if not match:
        match = re.search(r"mFocusedApp=.*?\s([A-Za-z0-9_.]+)/([A-Za-z0-9_.$]+)", out)
    if not match:
        return "", ""
    return match.group(1), match.group(2)


def dump_xml(serial: str, timeout: int = 8) -> str:
    remote = "/sdcard/utg_explorer_window.xml"
    for command in (
        ["shell", "uiautomator", "dump", remote],
        ["shell", "uiautomator", "dump", "--compressed", remote],
    ):
        try:
            run_adb(serial, command, timeout=timeout)
            xml = str(run_adb(serial, ["exec-out", "cat", remote], timeout=timeout))
            start = xml.find("<?xml")
            return xml[start:].strip() if start >= 0 else xml.strip()
        except HarnessError:
            continue
    return ""


def parse_bounds(value: str) -> tuple[int, int, int, int] | None:
    match = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", value or "")
    if not match:
        return None
    return tuple(int(part) for part in match.groups())  # type: ignore[return-value]


def compact_text(value: str, limit: int = 52) -> str:
    return re.sub(r"\s+", " ", value or "").strip()[:limit]


def node_label(node: ET.Element) -> str:
    text = compact_text(node.attrib.get("text", ""), 36)
    desc = compact_text(node.attrib.get("content-desc", ""), 36)
    rid = node.attrib.get("resource-id", "").split("/")[-1]
    cls = node.attrib.get("class", "")
    if text and desc and text != desc:
        return f"{text}/{desc}"
    if text or desc:
        return text or desc
    if rid:
        return rid
    return "" if cls in GENERIC_WORDS else compact_text(cls, 36)


def parse_ui_xml(xml: str) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    if not xml:
        return [], [], {
            "xml_available": False,
            "node_count": 0,
            "clickable_count": 0,
            "stable_controls": [],
            "scrollable_regions": [],
        }
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return [], [], {
            "xml_available": False,
            "node_count": 0,
            "clickable_count": 0,
            "stable_controls": [],
            "scrollable_regions": [],
        }

    texts: list[str] = []
    text_seen: set[str] = set()
    candidates: list[dict[str, Any]] = []
    cand_seen: set[tuple[str, int, int]] = set()
    classes: dict[str, int] = {}
    clickable_count = 0
    scrollable_regions: list[dict[str, Any]] = []

    for node in root.iter("node"):
        cls = node.attrib.get("class", "")
        if cls:
            classes[cls] = classes.get(cls, 0) + 1
        label = node_label(node)
        if label and label not in text_seen:
            text_seen.add(label)
            texts.append(label)
        bounds = parse_bounds(node.attrib.get("bounds", ""))
        if not bounds:
            continue
        scrollable = node.attrib.get("scrollable") == "true"
        if scrollable:
            x1, y1, x2, y2 = bounds
            scrollable_regions.append(
                {
                    "class_name": cls,
                    "resource_id": node.attrib.get("resource-id", ""),
                    "bounds": [x1, y1, x2, y2],
                    "center": [(x1 + x2) // 2, (y1 + y2) // 2],
                    "axis_hint": "vertical" if (y2 - y1) >= (x2 - x1) else "horizontal",
                }
            )
        clickable = node.attrib.get("clickable") == "true" or node.attrib.get("long-clickable") == "true"
        if clickable:
            clickable_count += 1
        if not clickable and not label:
            continue
        x1, y1, x2, y2 = bounds
        if x2 <= x1 or y2 <= y1 or x2 - x1 < 6 or y2 - y1 < 6:
            continue
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        key = (label, cx // 8, cy // 8)
        if key in cand_seen:
            continue
        cand_seen.add(key)
        risk = any(keyword in label for keyword in RISK_KEYWORDS)
        score = (8 if clickable else 0) + (5 if label else 0) + sum(6 for k in HIGH_VALUE_KEYWORDS if k in label)
        if risk:
            score -= 12
        candidates.append(
            {
                "label": label or "无文本控件",
                "text": compact_text(node.attrib.get("text", "")),
                "desc": compact_text(node.attrib.get("content-desc", "")),
                "resource_id": node.attrib.get("resource-id", ""),
                "class_name": cls,
                "bounds": [x1, y1, x2, y2],
                "center": [cx, cy],
                "clickable": clickable,
                "risk": risk,
                "score": score,
            }
        )

    candidates.sort(key=lambda item: (-int(item["score"]), item["bounds"][1], item["bounds"][0]))
    for index, candidate in enumerate(candidates[:60], start=1):
        candidate["index"] = index
    stable_controls = [
        item["label"]
        for item in candidates
        if item["label"] and item["label"] != "无文本控件" and not looks_personalized(item["label"])
    ][:24]
    structure = {
        "xml_available": True,
        "node_count": sum(classes.values()),
        "clickable_count": clickable_count,
        "class_counts": dict(sorted(classes.items())[:20]),
        "stable_controls": stable_controls,
        "scrollable_regions": scrollable_regions[:12],
    }
    return texts[:120], candidates[:60], structure


def looks_personalized(label: str) -> bool:
    if re.search(r"\d{2,}|万|金币|热度|第\d+|用户\d+", label):
        return True
    return any(keyword in label for keyword in LOW_VALUE_KEYWORDS)


def hash_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 128), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def structural_hash(activity: str, structure: dict[str, Any]) -> str:
    payload = {
        "activity": activity,
        "node_count": structure.get("node_count"),
        "clickable_count": structure.get("clickable_count"),
        "stable_controls": structure.get("stable_controls", [])[:18],
    }
    return hashlib.sha1(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def bounds_csv(bounds: list[int] | tuple[int, int, int, int] | None) -> str:
    if not bounds:
        return ""
    return ",".join(str(int(part)) for part in bounds)


def scroll_region_label(region: dict[str, Any], index: int) -> str:
    bounds = region.get("bounds") or [0, 0, 0, 0]
    x1, y1, x2, y2 = [int(part) for part in bounds]
    width, height = x2 - x1, y2 - y1
    axis = region.get("axis_hint", "vertical")
    rid = str(region.get("resource_id", "")).split("/")[-1]

    if axis == "horizontal":
        if y2 < 360:
            return "顶部频道栏"
        if width >= 700:
            return "横向内容区域"
        return f"横向可滑区域{index}"
    if height >= 900 and width >= 700:
        return "主内容列表"
    if "recycler" in str(region.get("class_name", "")).lower() or rid:
        return "局部内容列表"
    return f"可滚动区域{index}"


def add_gesture_candidate(
    candidates: list[dict[str, Any]],
    *,
    action: str,
    target: str,
    direction: str,
    bounds: list[int] | None,
    priority: str,
    reason: str,
) -> None:
    key = (action, direction, bounds_csv(bounds))
    if any((item["action"], item["direction"], bounds_csv(item.get("bounds"))) == key for item in candidates):
        return
    score = 24 if priority == "high" else 14
    if direction in {"up", "left"}:
        score += 4
    candidates.append(
        {
            "action": action,
            "target": target,
            "gesture": "swipe",
            "direction": direction,
            "bounds": bounds,
            "priority": priority,
            "status": "pending",
            "score": score,
            "reason": reason,
            "attach_spec": (
                f"{action}=>{target}|priority={priority}|status=pending|gesture=swipe"
                f"|direction={direction}"
                f"{'|bounds=' + bounds_csv(bounds) if bounds else ''}"
            ),
            "command_hint": (
                f"swipe --action {action} --direction {direction}"
                f"{' --bounds ' + bounds_csv(bounds) if bounds else ''}"
            ),
        }
    )


def derive_gesture_candidates(activity: str, label_hint: str, structure: dict[str, Any]) -> list[dict[str, Any]]:
    gesture_candidates: list[dict[str, Any]] = []
    for index, region in enumerate(structure.get("scrollable_regions", []) or [], start=1):
        region_name = scroll_region_label(region, index)
        bounds = [int(part) for part in region.get("bounds", [])] if region.get("bounds") else None
        axis = region.get("axis_hint", "vertical")
        if axis == "horizontal":
            add_gesture_candidate(
                gesture_candidates,
                action=f"左滑{region_name}",
                target=f"{region_name}横向更多内容态",
                direction="left",
                bounds=bounds,
                priority="high",
                reason="UI XML 标记为横向可滑组件",
            )
            add_gesture_candidate(
                gesture_candidates,
                action=f"右滑{region_name}",
                target=f"{region_name}横向回退态",
                direction="right",
                bounds=bounds,
                priority="normal",
                reason="UI XML 标记为横向可滑组件",
            )
        else:
            add_gesture_candidate(
                gesture_candidates,
                action=f"上滑{region_name}",
                target=f"{region_name}下滑后状态",
                direction="up",
                bounds=bounds,
                priority="high",
                reason="UI XML 标记为纵向可滚动组件",
            )
            add_gesture_candidate(
                gesture_candidates,
                action=f"下滑{region_name}",
                target=f"{region_name}上滑回退态",
                direction="down",
                bounds=bounds,
                priority="normal",
                reason="UI XML 标记为纵向可滚动组件",
            )

    reader_like = "Reader" in activity or "阅读" in label_hint or "正文" in label_hint
    if reader_like and not gesture_candidates:
        add_gesture_candidate(
            gesture_candidates,
            action="左滑下一页",
            target="正文下一页状态",
            direction="left",
            bounds=None,
            priority="high",
            reason="阅读器/正文页常见横向翻页；XML 可能不可用，需截图证据辅助判断",
        )
        add_gesture_candidate(
            gesture_candidates,
            action="右滑上一页",
            target="正文上一页状态",
            direction="right",
            bounds=None,
            priority="normal",
            reason="阅读器/正文页常见横向翻页；XML 可能不可用，需截图证据辅助判断",
        )

    gesture_candidates.sort(key=lambda item: (-int(item["score"]), item["action"]))
    for index, candidate in enumerate(gesture_candidates[:24], start=1):
        candidate["index"] = index
    return gesture_candidates[:24]


def next_step_index(evidence_dir: Path) -> int:
    screenshots = evidence_dir / "screenshots"
    screenshots.mkdir(parents=True, exist_ok=True)
    max_index = 0
    for path in screenshots.glob("step_*.png"):
        match = re.match(r"step_(\d+)_", path.name)
        if match:
            max_index = max(max_index, int(match.group(1)))
    return max_index + 1


def observe(serial: str, evidence_dir: Path, label: str, wait: float = 2.0) -> dict[str, Any]:
    if wait > 0:
        time.sleep(wait)
    step = next_step_index(evidence_dir)
    safe_label = safe_name(label, 28)
    screenshots = evidence_dir / "screenshots"
    xml_dir = evidence_dir / "xml"
    obs_dir = evidence_dir / "observations"
    screenshots.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    obs_dir.mkdir(parents=True, exist_ok=True)

    screenshot_path = screenshots / f"step_{step:04d}_{safe_label}.png"
    xml_path = xml_dir / f"step_{step:04d}_{safe_label}.xml"
    package, activity = current_focus(serial)
    screenshot_path.write_bytes(run_adb(serial, ["exec-out", "screencap", "-p"], binary=True, timeout=20))  # type: ignore[arg-type]
    xml = dump_xml(serial)
    xml_path.write_text(xml, encoding="utf-8")
    texts, candidates, structure = parse_ui_xml(xml)
    gesture_candidates = derive_gesture_candidates(activity, label, structure)
    obs = {
        "id": f"O{step:04d}",
        "label_hint": safe_name(label),
        "observed_at": now_iso(),
        "package": package,
        "activity": activity,
        "screenshot": str(screenshot_path),
        "screenshot_hash": hash_file(screenshot_path),
        "xml": str(xml_path),
        "texts": texts,
        "candidates": candidates,
        "gesture_candidates": gesture_candidates,
        "action_candidates": {
            "tap": candidates,
            "gesture": gesture_candidates,
        },
        "action_space_summary": {
            "tap_candidate_count": len(candidates),
            "gesture_candidate_count": len(gesture_candidates),
            "scrollable_region_count": len(structure.get("scrollable_regions", []) or []),
            "paradigm": "tap + swipe/scroll + back + input_text",
        },
        "stable_features": {
            "activity": activity,
            "structure": structure,
            "structural_hash": structural_hash(activity, structure),
        },
        "risk": any(any(keyword in text for keyword in RISK_KEYWORDS) for text in texts),
    }
    obs_path = obs_dir / f"step_{step:04d}_{safe_label}.json"
    obs["observation_path"] = str(obs_path)
    obs_path.write_text(json.dumps(obs, ensure_ascii=False, indent=2), encoding="utf-8")
    return obs


def walk_nodes(node: dict[str, Any], path: tuple[int, ...] = ()):
    yield node, path
    for index, child in enumerate(node.get("children", []) or []):
        if isinstance(child, dict):
            yield from walk_nodes(child, path + (index,))


def find_node(tree: dict[str, Any], name: str, node_types: set[str] | None = None) -> dict[str, Any] | None:
    wanted = normalize_name(name)
    for node, _ in walk_nodes(tree):
        if node_types and node.get("type") not in node_types:
            continue
        if normalize_name(node.get("name", "")) == wanted:
            node.setdefault("children", [])
            return node
    return None


def find_or_create_state(tree: dict[str, Any], name: str, main_name: str = DEFAULT_MAIN_NAME) -> dict[str, Any]:
    found = find_node(tree, name, {"state", "page", "main"})
    if found is not None:
        if found.get("type") == "page":
            found["type"] = "state"
        found.setdefault("children", [])
        return found
    main = find_node(tree, main_name, {"main"})
    if main is None:
        tree.setdefault("children", [])
        main = {"name": main_name, "type": "main", "children": []}
        tree["children"].append(main)
    state = {"name": safe_name(name), "type": "state", "children": [], "created_by": "utg_explorer_harness"}
    main.setdefault("children", []).append(state)
    return state


def evidence_values(node: dict[str, Any], key: str) -> set[str]:
    values: set[str] = set()
    for item in node.get("evidence", []) or []:
        if isinstance(item, dict) and item.get(key):
            values.add(str(item[key]))
    if key == "activity" and node.get("observed_activity"):
        values.add(str(node["observed_activity"]))
    if key == "screenshot_hash" and node.get("screenshot_hash"):
        values.add(str(node["screenshot_hash"]))
    if key == "structural_hash" and node.get("structural_hash"):
        values.add(str(node["structural_hash"]))
    return values


def anchor_score(node: dict[str, Any], observation: dict[str, Any] | None) -> int:
    score = 0
    if node.get("pending"):
        score += 80
    if not node.get("evidence") and not node.get("last_screenshot"):
        score += 10
    if observation:
        activity = observation.get("activity")
        screenshot_hash = observation.get("screenshot_hash")
        structural_hash = observation.get("structural_hash") or (
            observation.get("stable_features") or {}
        ).get("structural_hash")
        if screenshot_hash and screenshot_hash in evidence_values(node, "screenshot_hash"):
            score += 160
        if structural_hash and structural_hash in evidence_values(node, "structural_hash"):
            score += 120
        activities = evidence_values(node, "activity")
        if activity and activity in activities:
            score += 100
        elif activity and activities:
            score -= 40
    if node.get("children"):
        score += 5
    return score


def find_anchor_candidates(tree: dict[str, Any], name: str) -> list[dict[str, Any]]:
    wanted = normalize_name(name)
    candidates: list[dict[str, Any]] = []
    action_node = None
    for node, _ in walk_nodes(tree):
        node_name = normalize_name(node.get("name", ""))
        if node_name != wanted:
            continue
        if node.get("type") in {"state", "page", "main"}:
            node.setdefault("children", [])
            if node.get("type") == "page":
                node["type"] = "state"
            candidates.append(node)
        if node.get("type") == "action" and action_node is None:
            action_node = node
    if action_node is not None:
        action_node.setdefault("children", [])
        target = next((child for child in action_node["children"] if child.get("type") in {"state", "page"}), None)
        if target is None:
            target = {
                "name": child_target_name(str(action_node.get("name", name))),
                "type": "state",
                "children": [],
                "pending": True,
            }
            action_node["children"].append(target)
        target.setdefault("children", [])
        if target.get("type") == "page":
            target["type"] = "state"
        candidates.append(target)
    return candidates


def find_or_create_anchor(
    tree: dict[str, Any],
    name: str,
    main_name: str = DEFAULT_MAIN_NAME,
    observation: dict[str, Any] | None = None,
    parent_path: str | None = None,
) -> dict[str, Any]:
    if parent_path:
        anchored = find_anchor_by_path(tree, parent_path)
        if anchored is not None:
            return anchored
        raise HarnessError(f"未找到精确父路径：{parent_path}")
    candidates = find_anchor_candidates(tree, name)
    if candidates:
        return max(candidates, key=lambda node: anchor_score(node, observation))
    return find_or_create_state(tree, name, main_name)


def child_target_name(action_name: str, target_override: str | None = None) -> str:
    if target_override:
        return safe_name(target_override)
    if "返回" in action_name or "关闭" in action_name:
        return "上一页/关闭后返回态"
    if any(word in action_name for word in ("上滑", "下滑", "横滑", "左滑", "右滑", "滚动", "翻页", "查看更多")):
        return "列表滚动后状态（待探索）"
    if "搜索" in action_name:
        return "搜索页"
    if "评论" in action_name:
        return "评论面板（待探索）"
    if "分享" in action_name:
        return "分享面板（待探索）"
    if "选集" in action_name or "集数" in action_name:
        return "选集/集数展示态（待探索）"
    if "剧卡" in action_name or "播放" in action_name:
        return "短剧播放页（待探索）"
    if any(keyword in action_name for keyword in RISK_KEYWORDS):
        return f"{action_name}展示态（红线）"
    return f"{action_name}展示态（待探索）"


def find_anchor_by_path(tree: dict[str, Any], raw_path: str) -> dict[str, Any] | None:
    separator = " / " if " / " in raw_path else "/"
    parts = [part.strip() for part in raw_path.split(separator) if part.strip()]
    if not parts:
        return None
    node = tree
    if normalize_name(parts[0]) == normalize_name(str(tree.get("name", ""))):
        parts = parts[1:]
    for part in parts:
        children = node.get("children", []) or []
        next_node = next(
            (child for child in children if normalize_name(child.get("name", "")) == normalize_name(part)),
            None,
        )
        if next_node is None:
            return None
        node = next_node
    node.setdefault("children", [])
    if node.get("type") == "action":
        target = next((child for child in node["children"] if child.get("type") in {"state", "page"}), None)
        if target is None:
            target = {
                "name": child_target_name(str(node.get("name", ""))),
                "type": "state",
                "children": [],
                "pending": True,
            }
            node["children"].append(target)
        target.setdefault("children", [])
        if target.get("type") == "page":
            target["type"] = "state"
        return target
    if node.get("type") == "page":
        node["type"] = "state"
    return node


def parse_action_spec(raw: str) -> dict[str, Any]:
    # Format: action=>target|priority=high|status=pending|risk=true|gesture=swipe|direction=up|bounds=0,0,1,1|note=...
    parts = [part.strip() for part in raw.split("|") if part.strip()]
    action_part = parts[0]
    if "=>" in action_part:
        action, target = [safe_name(part) for part in action_part.split("=>", 1)]
    else:
        action, target = safe_name(action_part), None
    spec: dict[str, Any] = {
        "action": action,
        "target": target,
        "priority": "normal",
        "status": "pending",
        "risk": any(keyword in action for keyword in RISK_KEYWORDS),
        "gesture": infer_gesture(action),
    }
    for option in parts[1:]:
        if "=" not in option:
            continue
        key, value = [part.strip() for part in option.split("=", 1)]
        if key in {"risk", "blocked", "pending"}:
            spec[key] = value.lower() in {"1", "true", "yes", "是"}
        else:
            spec[key] = value
    if any(exception == action for exception in SAFE_ACTION_EXCEPTIONS):
        spec["risk"] = False
    return spec


def parse_bounds_csv(value: str) -> list[int] | None:
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    if len(parts) != 4:
        return None
    try:
        return [int(part) for part in parts]
    except ValueError:
        return None


def infer_gesture(action: str) -> str:
    if any(word in action for word in ("上滑", "下滑", "横滑", "左滑", "右滑", "滚动", "翻页")):
        return "swipe"
    if "返回" in action or "关闭" in action:
        return "back"
    if "输入" in action:
        return "input_text"
    return "tap"


def infer_swipe_direction(action: str) -> str | None:
    if "上滑" in action:
        return "up"
    if "下滑" in action:
        return "down"
    if "左滑" in action or "横滑" in action:
        return "left"
    if "右滑" in action:
        return "right"
    return None


def node_semantic_blob(node: dict[str, Any] | None, fallback: str = "") -> str:
    if not node:
        return fallback
    parts = [str(node.get("name", "")), str(node.get("observed_activity", "")), str(node.get("notes", ""))]
    for item in node.get("evidence", []) or []:
        if isinstance(item, dict):
            parts.extend(
                [
                    str(item.get("activity", "")),
                    str(item.get("screenshot", "")),
                    str(item.get("xml", "")),
                ]
            )
        elif item:
            parts.append(str(item))
    return " ".join(part for part in parts if part)


def infer_surface_kind(text: str, activity: str = "") -> str:
    blob = f"{text} {activity}"
    if any(word in blob for word in ("听书播放页", "听书", "音频阅读")):
        return "reader"
    if any(word in blob for word in ("书籍详情页", "书籍详情", "更多书评", "热门书评")):
        return "book_detail"
    if any(word in blob for word in ("正文阅读页", "阅读器控制层", "目录抽屉", "阅读设置面板", "ReaderActivity")):
        return "reader"
    if any(word in blob for word in ("更多菜单", "播放设置", "倍速", "清晰度", "弹幕设置", "字体大小", "定时关闭")):
        return "player_settings"
    if any(word in blob for word in ("剧评回复", "回复列表", "评论详情", "评论面板", "评论列表", "剧评", "Comment")):
        return "comment"
    if any(word in blob for word in ("选集", "集数", "剧集选择", "episode")):
        return "episode"
    if any(word in blob for word in ("横屏", "全屏", "LandActivity")):
        return "fullscreen_player"
    if any(word in blob for word in ("播放页", "播放态", "短剧播放", "剧卡播放", "切集播放", "ShortSeriesActivity")):
        return "player"
    if any(word in blob for word in ("筛选页", "筛选结果", "筛选面板", "分类筛选", "BulletActivity")):
        return "filter"
    if any(word in blob for word in ("排行榜", "榜单", "RankingActivity")):
        return "ranking"
    if any(word in blob for word in ("搜索结果", "搜索页", "SearchActivity")):
        return "search"
    if any(word in blob for word in ("剧场页", "剧场tab")):
        return "theater"
    if any(word in blob for word in ("首页", "推荐流", "feed")):
        return "feed"
    if any(word in blob for word in ("我的页", "个人资料", "Profile")):
        return "profile"
    if any(word in blob for word in ("福利中心", "赚钱", "任务")):
        return "welfare"
    return "unknown"


def infer_action_kind(action: str, target: str, gesture: str | None) -> str:
    blob = f"{action} {target}"
    if "返回" in action or "关闭" in action or gesture == "back":
        return "return"
    if gesture == "swipe" or any(word in action for word in ("上滑", "下滑", "横滑", "左滑", "右滑", "滚动", "翻页")):
        return "scroll"
    if "搜索" in blob:
        return "search"
    if any(word in blob for word in ("更多菜单", "播放设置", "倍速", "清晰度", "弹幕设置", "字体大小", "定时关闭", "投屏")):
        return "player_settings"
    if any(word in blob for word in ("评论", "剧评", "回复")):
        return "comment"
    if any(word in blob for word in ("书评", "点评")):
        return "comment"
    if any(word in blob for word in ("阅读", "目录", "章节", "翻页", "听书", "书籍详情", "书卡")):
        return "reader"
    if any(word in blob for word in ("选集", "集数", "剧集选择")):
        return "episode"
    if any(word in blob for word in ("筛选", "分类")):
        return "filter"
    if any(word in blob for word in ("排行榜", "榜单")):
        return "ranking"
    if any(word in blob for word in ("剧卡", "卡片", "条目", "播放", "观看完整", "详情")):
        return "content_detail"
    if any(word in blob for word in ("点赞", "收藏", "分享", "关注", "领取")):
        return "interaction"
    return "unknown"


EXPECTED_TARGET_KINDS = {
    "comment": {"comment", "unknown"},
    "episode": {"episode", "player", "unknown"},
    "player_settings": {"player_settings", "fullscreen_player", "unknown"},
    "filter": {"filter", "search", "theater", "unknown"},
    "ranking": {"ranking", "unknown"},
    "search": {"search", "unknown"},
    "content_detail": {"player", "fullscreen_player", "unknown"},
    "reader": {"reader", "book_detail", "comment", "unknown"},
}

LISTING_KINDS = {"search", "filter", "ranking", "theater", "profile", "welfare"}
PLAYER_ONLY_ACTION_KINDS = {"comment", "episode", "player_settings"}
OVERLAY_KINDS = {"comment", "episode", "player_settings", "filter"}


def online_mount_issues(
    parent_node: dict[str, Any],
    spec: dict[str, Any],
    target_name: str,
    observation: dict[str, Any] | None,
) -> list[str]:
    if str(spec.get("mount", "")).lower() in {"force", "trusted", "skip"}:
        return []
    if spec.get("risk") or spec.get("status") == "defer":
        return []

    parent_kind = infer_surface_kind(node_semantic_blob(parent_node), str(parent_node.get("observed_activity", "")))
    if observation and parent_kind == "unknown":
        parent_kind = infer_surface_kind(
            str(parent_node.get("name", "")),
            str(observation.get("activity", "")),
        )
    action_kind = infer_action_kind(str(spec.get("action", "")), target_name, spec.get("gesture"))
    target_kind = infer_surface_kind(target_name)
    issues: list[str] = []

    if parent_kind in LISTING_KINDS and action_kind in PLAYER_ONLY_ACTION_KINDS:
        issues.append(f"列表/入口页 `{parent_kind}` 下出现播放层动作 `{action_kind}`，需确认是否漏挂了内容详情/播放页。")
    if parent_kind == "comment" and action_kind in {"episode", "player_settings", "filter", "ranking"}:
        issues.append(f"评论/剧评面板下出现 `{action_kind}` 动作，需确认父节点是否应为播放页或设置页。")
    if parent_kind == "episode" and action_kind in {"comment", "player_settings", "filter", "ranking"}:
        issues.append(f"选集面板下出现 `{action_kind}` 动作，需确认是否应先回到播放页。")
    if parent_kind == "player_settings" and action_kind in {"comment", "episode", "filter", "ranking", "content_detail"}:
        issues.append(f"播放设置面板下出现 `{action_kind}` 动作，需确认是否错误继承了播放页组件。")

    expected = EXPECTED_TARGET_KINDS.get(action_kind)
    if expected and target_kind not in expected:
        issues.append(f"动作 `{action_kind}` 的目标 `{target_name}` 被识别为 `{target_kind}`，与期望 {sorted(expected)} 不一致。")

    if action_kind == "return" and parent_kind in OVERLAY_KINDS and target_kind in OVERLAY_KINDS and target_kind != parent_kind:
        issues.append(f"关闭/返回动作从 `{parent_kind}` 指向另一个浮层 `{target_kind}`，更可能应回到上一层主体状态。")

    return issues


def apply_mount_check(
    action_node: dict[str, Any],
    target: dict[str, Any],
    issues: list[str],
    mode: str,
) -> None:
    checked = {
        "scope": "online_local",
        "checked_at": now_iso(),
        "status": "passed" if not issues else "needs_review",
        "issues": issues,
    }
    action_node["mount_check"] = checked
    target["mount_check"] = checked
    if not issues:
        target.pop("needs_reobserve", None)
        return
    if mode == "warn":
        return
    action_node["blocked"] = True
    action_node["status"] = "needs_review"
    target["needs_reobserve"] = True
    target.pop("pending", None)
    note = "轻量挂载约束未通过： " + "；".join(issues)
    action_node["notes"] = f"{action_node.get('notes', '')}；{note}".strip("；")
    target["notes"] = f"{target.get('notes', '')}；{note}".strip("；")


def append_evidence(node: dict[str, Any], observation: dict[str, Any] | None, source: str) -> None:
    if not observation:
        return
    evidence = {
        "source": source,
        "observed_at": observation.get("observed_at"),
        "screenshot": observation.get("screenshot"),
        "screenshot_hash": observation.get("screenshot_hash"),
        "xml": observation.get("xml"),
        "package": observation.get("package"),
        "activity": observation.get("activity"),
        "stable_features": observation.get("stable_features"),
        "observation_path": observation.get("observation_path"),
    }
    node.setdefault("evidence", [])
    if not any(item.get("screenshot_hash") == evidence["screenshot_hash"] for item in node["evidence"]):
        node["evidence"].append(evidence)
    node["last_screenshot"] = evidence["screenshot"]
    node["observed_activity"] = evidence["activity"]
    node["observed_at"] = evidence["observed_at"]
    node["structural_hash"] = (evidence.get("stable_features") or {}).get("structural_hash")


def attach(
    tree_path: Path,
    web_tree_path: Path | None,
    parent: str,
    state: str,
    action_specs: list[str],
    observation_path: Path | None,
    main_name: str = DEFAULT_MAIN_NAME,
    mount_check: str = "guard",
    parent_path: str | None = None,
) -> dict[str, Any]:
    tree = read_json(tree_path)
    observation = read_json(observation_path) if observation_path else None
    parent_node = find_or_create_anchor(tree, parent, main_name, observation, parent_path)
    if state:
        parent_node["name"] = safe_name(state)
    append_evidence(parent_node, observation, "state_observation")
    parent_node.pop("pending", None)
    parent_node.setdefault("children", [])

    stats: dict[str, Any] = {"actions_attached": 0, "mount_warnings": []}
    existing = {normalize_name(child.get("name", "")): child for child in parent_node["children"]}
    for raw_spec in action_specs:
        spec = parse_action_spec(raw_spec)
        action_name = spec["action"]
        key = normalize_name(action_name)
        if key in existing:
            action_node = existing[key]
            action_node.setdefault("children", [])
        else:
            action_node = {"name": action_name, "type": "action", "children": [], "created_by": "utg_explorer_harness"}
            parent_node["children"].append(action_node)
        action_node["priority"] = spec.get("priority", "normal")
        action_node["status"] = spec.get("status", "pending")
        action_node["gesture"] = spec.get("gesture", infer_gesture(action_name))
        if spec.get("direction"):
            action_node["direction"] = spec["direction"]
        if spec.get("bounds"):
            action_node["bounds"] = parse_bounds_csv(str(spec["bounds"])) or spec["bounds"]
        if spec.get("region"):
            action_node["region"] = spec["region"]
        if spec.get("axis"):
            action_node["axis"] = spec["axis"]
        action_node["risk"] = bool(spec.get("risk")) or any(keyword in action_name for keyword in RISK_KEYWORDS)
        if any(exception == action_name for exception in SAFE_ACTION_EXCEPTIONS):
            action_node["risk"] = False
        if spec.get("blocked"):
            action_node["blocked"] = True
        if spec.get("note"):
            action_node["notes"] = spec["note"]
        append_evidence(action_node, observation, "action_visible_on_state")

        target_name = child_target_name(action_name, spec.get("target"))
        issues = [] if mount_check == "off" else online_mount_issues(parent_node, spec, target_name, observation)
        target = None
        for child in action_node["children"]:
            if child.get("type") in {"state", "page"} and normalize_name(child.get("name", "")) == normalize_name(target_name):
                target = child
                break
        if target is None:
            target = {
                "name": target_name,
                "type": "state",
                "children": [],
            }
            action_node["children"].append(target)
        if spec.get("status", "pending") == "pending" and not target.get("children"):
            target["pending"] = True
        if action_node.get("risk"):
            target["risk"] = True
        if spec.get("blocked"):
            target["blocked"] = True
        if spec.get("note"):
            target["notes"] = spec["note"]
        if mount_check != "off":
            apply_mount_check(action_node, target, issues, mount_check)
            if issues:
                stats["mount_warnings"].append(
                    {
                        "parent": parent_node.get("name"),
                        "action": action_name,
                        "target": target_name,
                        "mode": mount_check,
                        "issues": issues,
                    }
                )
        stats["actions_attached"] += 1

    write_tree_outputs(tree, tree_path, web_tree_path)
    return stats


def seed_tree(main_name: str) -> dict[str, Any]:
    return {
        "name": "ROOT",
        "type": "root",
        "children": [
            {
                "name": main_name,
                "type": "main",
                "children": [
                    {
                        "name": "红线规则",
                        "type": "state",
                        "children": [
                            {
                                "name": "登录/授权/实名/提现/充值/支付/安全验证等到展示态即停手",
                                "type": "action",
                                "status": "defer",
                                "risk": True,
                                "notes": "红线规则说明节点，不进入普通待探索队列。",
                                "children": [
                                    {
                                        "name": "红线-不点击",
                                        "type": "state",
                                        "children": [],
                                        "risk": True,
                                        "notes": "策略说明占位，不执行。",
                                    }
                                ],
                            }
                        ],
                    }
                ],
                "created_by": "utg_explorer_harness",
                "updated_at": now_iso(),
            }
        ],
    }


def pending_actions(tree: dict[str, Any]) -> list[dict[str, Any]]:
    actions = []
    for node, path in walk_nodes(tree):
        if node.get("type") != "action":
            continue
        target_states = [child for child in node.get("children", []) if child.get("type") in {"state", "page"}]
        unresolved = any(child.get("pending") or not child.get("children") for child in target_states) or node.get("status") == "pending"
        if not unresolved:
            continue
        mount_status = (node.get("mount_check") or {}).get("status")
        mount_needs_review = mount_status == "needs_review"
        risk = bool(
            node.get("risk")
            or node.get("blocked")
            or mount_needs_review
            or any(child.get("risk") or child.get("blocked") for child in target_states)
        )
        name = str(node.get("name", ""))
        priority = str(node.get("priority", "normal"))
        score = sum(10 for keyword in HIGH_VALUE_KEYWORDS if keyword in name)
        score += {"critical": 30, "high": 20, "normal": 5, "low": -10}.get(priority, 0)
        if node.get("gesture") == "swipe":
            score += 18
            if node.get("direction") in {"up", "left"}:
                score += 4
        score -= 100 if risk else 0
        score -= 80 if mount_needs_review else 0
        score -= 15 if "待重新采集" in json.dumps(node, ensure_ascii=False) else 0
        gesture = node.get("gesture", infer_gesture(name))
        bounds = node.get("bounds")
        direction = node.get("direction") or infer_swipe_direction(name)
        command_hint = ""
        if gesture == "swipe":
            command_hint = f"swipe --action {name}"
            if direction:
                command_hint += f" --direction {direction}"
            if isinstance(bounds, list) and len(bounds) == 4:
                command_hint += f" --bounds {bounds_csv(bounds)}"
        elif gesture == "tap":
            command_hint = f"tap --action {name} --x <x> --y <y>"
        elif gesture == "input_text":
            command_hint = f"input-text --action {name} --text <text>"
        elif gesture == "back":
            command_hint = f"back --action {name}"
        actions.append(
            {
                "path": " / ".join(path_names(tree, path)),
                "action": name,
                "score": score,
                "priority": priority,
                "risk": risk,
                "blocked": bool(node.get("blocked")),
                "mount_status": mount_status or "unchecked",
                "needs_reobserve": bool(
                    node.get("needs_reobserve") or any(child.get("needs_reobserve") for child in target_states)
                ),
                "target": target_states[0].get("name") if target_states else "",
                "gesture": gesture,
                "direction": direction,
                "bounds": bounds,
                "region": node.get("region"),
                "command_hint": command_hint,
            }
        )
    actions.sort(key=lambda item: (-item["score"], item["path"]))
    return actions


def target_state_resolved(target: dict[str, Any]) -> bool:
    if target.get("blocked") or target.get("risk"):
        return False
    return bool(target.get("children") or target.get("evidence") or target.get("last_screenshot"))


def reconcile_tree(tree: dict[str, Any]) -> dict[str, int]:
    """Keep action statuses aligned with evidence-backed target states."""
    stats = {"actions_marked_done": 0, "stale_pending_removed": 0, "empty_targets": 0}
    for node, _ in walk_nodes(tree):
        node_type = node.get("type")
        if node_type in {"state", "page"} and node.get("pending") and (node.get("children") or node.get("evidence")):
            node.pop("pending", None)
            stats["stale_pending_removed"] += 1
        if node_type != "action":
            continue
        if node.get("blocked") or node.get("risk") or node.get("status") == "defer":
            continue
        target_states = [child for child in node.get("children", []) if child.get("type") in {"state", "page"}]
        if not target_states:
            continue
        if any(not target_state_resolved(target) for target in target_states):
            stats["empty_targets"] += 1
            continue
        if node.get("status") != "done":
            node["status"] = "done"
            node["reconciled_at"] = now_iso()
            stats["actions_marked_done"] += 1
    return stats


def path_names(tree: dict[str, Any], path: tuple[int, ...]) -> list[str]:
    names = [tree.get("name", "ROOT")]
    node = tree
    for index in path:
        node = node.get("children", [])[index]
        names.append(str(node.get("name", "")))
    return names


def policy_allowed(action: str, allow_risk_display: bool = False) -> tuple[bool, str]:
    if action in SAFE_ACTION_EXCEPTIONS:
        return True, ""
    hit = [keyword for keyword in RISK_KEYWORDS if keyword in action]
    if not hit:
        return True, ""
    if allow_risk_display and all(keyword not in action for keyword in ("确认", "提交", "支付", "提现", "充值", "发送", "验证码")):
        return True, f"命中红线词 {hit}，仅允许进入展示态。"
    return False, f"命中红线词 {hit}，拒绝执行。"


def tap(serial: str, x: int, y: int, wait: float) -> None:
    run_adb(serial, ["shell", "input", "tap", str(x), str(y)], timeout=10)
    time.sleep(wait)


def swipe(serial: str, direction: str, wait: float, bounds: list[int] | None = None) -> dict[str, Any]:
    width, height = screen_size(serial)
    if bounds:
        x1, y1, x2, y2 = bounds
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        left = x1 + max(20, (x2 - x1) // 6)
        right = x2 - max(20, (x2 - x1) // 6)
        top = y1 + max(20, (y2 - y1) // 6)
        bottom = y2 - max(20, (y2 - y1) // 6)
    else:
        cx, cy = width // 2, height // 2
        left, right = int(width * 0.18), int(width * 0.82)
        top, bottom = int(height * 0.28), int(height * 0.82)

    presets = {
        "up": (cx, bottom, cx, top),
        "down": (cx, top, cx, bottom),
        "left": (right, cy, left, cy),
        "right": (left, cy, right, cy),
    }
    if direction not in presets:
        raise HarnessError("滑动方向只支持 up/down/left/right")
    x_start, y_start, x_end, y_end = presets[direction]
    run_adb(
        serial,
        ["shell", "input", "swipe", str(x_start), str(y_start), str(x_end), str(y_end), "420"],
        timeout=10,
    )
    time.sleep(wait)
    return {"direction": direction, "from": [x_start, y_start], "to": [x_end, y_end], "bounds": bounds}


def screen_size(serial: str) -> tuple[int, int]:
    out = str(run_adb(serial, ["shell", "wm", "size"], timeout=10))
    match = re.search(r"(\d+)x(\d+)", out)
    if not match:
        return 1080, 2340
    return int(match.group(1)), int(match.group(2))


def input_text(serial: str, text: str, wait: float) -> None:
    escaped = text.replace(" ", "%s")
    run_adb(serial, ["shell", "input", "text", escaped], timeout=10)
    time.sleep(wait)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="UTG Explorer 外部执行 harness")
    parser.add_argument("--serial", default=DEFAULT_SERIAL)
    parser.add_argument("--tree", default=str(DEFAULT_TREE))
    parser.add_argument("--web-tree", default=str(DEFAULT_WEB_TREE) if DEFAULT_WEB_TREE else None)
    parser.add_argument("--evidence-dir", default=str(DEFAULT_EVIDENCE_DIR))
    parser.add_argument("--main-name", default=DEFAULT_MAIN_NAME)
    sub = parser.add_subparsers(dest="command", required=True)

    observe_parser = sub.add_parser("observe", help="等待、截图、dump XML、提取候选与稳定特征")
    observe_parser.add_argument("--label", default="当前页面")
    observe_parser.add_argument("--wait", type=float, default=2.0)

    attach_parser = sub.add_parser("attach", help="把当前分析结果写入 UTG")
    attach_parser.add_argument("--parent", required=True)
    attach_parser.add_argument("--parent-path", help="可选精确父路径，用 / 分隔；用于同名节点消歧")
    attach_parser.add_argument("--state", default="")
    attach_parser.add_argument("--observation")
    attach_parser.add_argument("--action", action="append", required=True, help="action=>target|priority=high|risk=true|status=defer|note=...")
    attach_parser.add_argument(
        "--mount-check",
        choices=["guard", "warn", "off"],
        default="guard",
        help="轻量在线挂载约束：guard 会拦截可疑边并移出普通待探索队列；warn 只记录；off 关闭。",
    )

    plan_parser = sub.add_parser("plan", help="读取 UTG 并列出下一批高价值待探索动作")
    plan_parser.add_argument("--limit", type=int, default=12)
    plan_parser.add_argument("--include-risk", action="store_true")

    sub.add_parser("reconcile", help="根据已有 evidence/children 修正 action pending/done 状态")

    act_parser = sub.add_parser("tap", help="执行一次通过红线 gate 的点击")
    act_parser.add_argument("--action", required=True)
    act_parser.add_argument("--x", type=int, required=True)
    act_parser.add_argument("--y", type=int, required=True)
    act_parser.add_argument("--wait", type=float, default=2.0)
    act_parser.add_argument("--allow-risk-display", action="store_true")

    swipe_parser = sub.add_parser("swipe", help="执行一次通过红线 gate 的滑动/滚动")
    swipe_parser.add_argument("--action", required=True)
    swipe_parser.add_argument("--direction", choices=["up", "down", "left", "right"], required=True)
    swipe_parser.add_argument("--bounds", help="可选滚动区域 x1,y1,x2,y2；不填则使用屏幕主体区域")
    swipe_parser.add_argument("--wait", type=float, default=2.0)

    back_parser = sub.add_parser("back", help="执行返回动作")
    back_parser.add_argument("--action", default="返回")
    back_parser.add_argument("--wait", type=float, default=2.0)

    input_parser = sub.add_parser("input-text", help="输入文本")
    input_parser.add_argument("--action", default="输入文本")
    input_parser.add_argument("--text", required=True)
    input_parser.add_argument("--wait", type=float, default=0.5)

    sub.add_parser("write-policy", help="写出红线系统提示词")
    sub.add_parser("init", help="初始化一个空 UTG 数据源")

    args = parser.parse_args(argv)
    tree_path = Path(args.tree)
    web_tree_path = Path(args.web_tree) if args.web_tree else None
    evidence_dir = Path(args.evidence_dir)

    if args.command == "observe":
        serial = choose_serial(args.serial)
        obs = observe(serial, evidence_dir, args.label, args.wait)
        print(json.dumps(obs, ensure_ascii=False, indent=2))
        return 0

    if args.command == "attach":
        stats = attach(
            tree_path,
            web_tree_path,
            args.parent,
            args.state,
            args.action,
            Path(args.observation) if args.observation else None,
            args.main_name,
            args.mount_check,
            args.parent_path,
        )
        print(f"已更新 UTG：{tree_path}")
        if web_tree_path:
            print(f"已同步网页数据：{web_tree_path}")
        if stats["mount_warnings"]:
            print("轻量挂载约束发现可疑边：")
            print(json.dumps(stats["mount_warnings"], ensure_ascii=False, indent=2))
        return 0

    if args.command == "plan":
        tree = read_json(tree_path)
        items = pending_actions(tree)
        if not args.include_risk:
            items = [item for item in items if not item["risk"] and not item["blocked"]]
        print(json.dumps(items[: args.limit], ensure_ascii=False, indent=2))
        return 0

    if args.command == "reconcile":
        tree = read_json(tree_path)
        stats = reconcile_tree(tree)
        write_tree_outputs(tree, tree_path, web_tree_path)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0

    if args.command == "tap":
        allowed, reason = policy_allowed(args.action, args.allow_risk_display)
        if not allowed:
            raise HarnessError(reason)
        if reason:
            print(reason)
        serial = choose_serial(args.serial)
        tap(serial, args.x, args.y, args.wait)
        print(f"已点击：{args.action} @({args.x},{args.y})")
        return 0

    if args.command == "swipe":
        allowed, reason = policy_allowed(args.action)
        if not allowed:
            raise HarnessError(reason)
        bounds = [int(part) for part in args.bounds.split(",")] if args.bounds else None
        if bounds is not None and len(bounds) != 4:
            raise HarnessError("--bounds 需要格式 x1,y1,x2,y2")
        serial = choose_serial(args.serial)
        detail = swipe(serial, args.direction, args.wait, bounds)
        print(json.dumps({"action": args.action, "gesture": "swipe", **detail}, ensure_ascii=False))
        return 0

    if args.command == "back":
        allowed, reason = policy_allowed(args.action)
        if not allowed:
            raise HarnessError(reason)
        serial = choose_serial(args.serial)
        run_adb(serial, ["shell", "input", "keyevent", "BACK"], timeout=10)
        time.sleep(args.wait)
        print(f"已返回：{args.action}")
        return 0

    if args.command == "input-text":
        allowed, reason = policy_allowed(args.action)
        if not allowed:
            raise HarnessError(reason)
        serial = choose_serial(args.serial)
        input_text(serial, args.text, args.wait)
        print(f"已输入文本：{args.action}")
        return 0

    if args.command == "write-policy":
        policy_path = evidence_dir / "redline_system_prompt.md"
        policy_path.parent.mkdir(parents=True, exist_ok=True)
        policy_path.write_text(REDLINE_SYSTEM_PROMPT, encoding="utf-8")
        print(f"已写出红线系统提示词：{policy_path}")
        return 0

    if args.command == "init":
        tree = seed_tree(args.main_name)
        write_tree_outputs(tree, tree_path, web_tree_path)
        print(f"已初始化 UTG：{tree_path}")
        if web_tree_path:
            print(f"已同步网页数据：{web_tree_path}")
        return 0

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except HarnessError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(2)
