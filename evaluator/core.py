from __future__ import annotations

import base64
import copy
import datetime as dt
import difflib
import hashlib
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Sequence

from PIL import Image, ImageChops, ImageStat
from task_metrics import EVALUATION_POLICY_VERSION, validate_terminal_review
from behavior_rules import (BEHAVIORS, correct_behavior, refresh_match_status,
                            normalize_transition_fields, validate_mapping, validate_scoring_behavior,
                            find_forward_reentry_candidates, apply_reentry_reviews)
from graph_context import (build_graph_context, resolve_node, matching_utg_nodes,
                           connected_candidates, normalize_completion_paths, unique_nodes)
from state_continuity import normalize_continuity, reference_scope, inherit_match, compact_match


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
DEFAULT_TASKS_PATH = Path(os.environ.get("GRACEBENCH_TASKS_PATH", WORKSPACE / "data" / "tasks" / "all_tasks.json"))
DEFAULT_UTG_PATH = Path(os.environ.get("GRACEBENCH_UTG_PATH", WORKSPACE / "data" / "utg" / "page_utg.json"))
VIDEO_EVALUATION_SKILL_PATH = ROOT / "docs" / "evaluation_contract.md"
MAPPING_CONTRACT_SECTIONS = (
    "Core Invariants",
    "Evidence Priority",
    "Ordered Mapping",
    "Behavior Vocabulary",
    "Video Causality Rules",
    "Deterministic Harness Guards",
)
TERMINAL_CONTRACT_SECTIONS = (
    "Evidence Priority",
    "Final Review",
    "Deterministic Harness Guards",
)
TRAJECTORY_CONTRACT_SECTIONS = (
    "Final Review",
    "Metric Contract",
)

RECOVERY_START_BEHAVIORS = {"deviation"}
RECOVERY_END_BEHAVIORS = {"on_path", "recovery"}


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            rows.append(value)
    return rows


def load_video_evaluation_contract() -> str:
    if not VIDEO_EVALUATION_SKILL_PATH.is_file():
        raise FileNotFoundError(
            f"video evaluation Skill not found: {VIDEO_EVALUATION_SKILL_PATH}"
        )
    return VIDEO_EVALUATION_SKILL_PATH.read_text(encoding="utf-8")


def video_evaluation_skill_metadata() -> dict[str, str]:
    contract = load_video_evaluation_contract()

    def frontmatter_value(key: str) -> str:
        match = re.search(
            rf'^{re.escape(key)}:\s*"?([^"\n]+)"?\s*$',
            contract,
            flags=re.MULTILINE,
        )
        return match.group(1).strip() if match else ""

    return {
        "name": frontmatter_value("name"),
        "version": frontmatter_value("version"),
        "path": str(VIDEO_EVALUATION_SKILL_PATH),
        "sha256": hashlib.sha256(contract.encode("utf-8")).hexdigest(),
    }


def _contract_excerpt(contract: str, headings: Sequence[str]) -> str:
    selected = set(headings)
    blocks: list[str] = []
    current: list[str] = []
    include = False
    for line in contract.splitlines():
        if line.startswith("## ") or line.startswith("### "):
            if include and current:
                blocks.append("\n".join(current).strip())
            title = line.lstrip("#").strip()
            include = title in selected
            current = [line] if include else []
        elif include:
            current.append(line)
    if include and current:
        blocks.append("\n".join(current).strip())
    return "\n\n".join(blocks)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip("\"'")


def load_default_environment() -> None:
    load_env_file(ROOT / ".env")


def _task_text(task: dict[str, Any]) -> str:
    return " ".join(
        str(task.get(key) or "")
        for key in ("plain_description", "test_case", "path", "domain")
    )


def _bigrams(value: str) -> set[str]:
    compact = re.sub(r"[\s，。；、：,.!！？→\"'（）()]+", "", value.lower())
    return {compact[index : index + 2] for index in range(max(0, len(compact) - 1))}


def task_similarity(instruction: str, task: dict[str, Any]) -> float:
    candidate = _task_text(task)
    left = _bigrams(instruction)
    right = _bigrams(candidate)
    overlap = len(left & right) / max(1, len(left | right))
    sequence = difflib.SequenceMatcher(
        None,
        re.sub(r"\s+", "", instruction),
        re.sub(r"\s+", "", str(task.get("test_case") or "")),
    ).ratio()
    path_tokens = [
        token.strip()
        for token in str(task.get("path") or "").split("→")
        if token.strip() and token.strip() in instruction
    ]
    path_signal = min(1.0, len(path_tokens) / 4)
    return round(overlap * 0.5 + sequence * 0.3 + path_signal * 0.2, 6)


def resolve_task(
    instruction: str,
    tasks_path: Path = DEFAULT_TASKS_PATH,
    task_number: int | None = None,
    run_id: str | None = None,
) -> tuple[dict[str, Any], float]:
    payload = read_json(tasks_path)
    tasks = payload.get("tasks") if isinstance(payload, dict) else payload
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"no tasks found in {tasks_path}")
    if run_id is not None:
        matched = [
            task
            for task in tasks
            if isinstance(task, dict)
            and str(task.get("run_id") or "") == run_id
        ]
        if len(matched) != 1:
            raise ValueError(
                f"run_id {run_id!r} resolved to {len(matched)} tasks "
                f"in {tasks_path}"
            )
        return copy.deepcopy(matched[0]), 1.0
    if task_number is not None:
        tasks = [
            task
            for task in tasks
            if isinstance(task, dict)
            and int(task.get("task_number", -1)) == task_number
        ]
        if not tasks:
            raise ValueError(f"task_number {task_number} not found in {tasks_path}")
    ranked = sorted(
        (
            (task_similarity(instruction, task), task)
            for task in tasks
            if isinstance(task, dict)
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    score, task = ranked[0]
    return copy.deepcopy(task), score


def _graph_types(graph: Any) -> dict[str, str]:
    result: dict[str, str] = {}

    def visit(node: Any) -> None:
        if not isinstance(node, dict):
            return
        name = str(node.get("name") or "").strip()
        if name:
            result[name] = str(node.get("type") or "")
        for child in node.get("children") or []:
            visit(child)

    visit(graph)
    for node in graph.get("nodes", graph.get("page_nodes", [])):
        role = "state" if "page_nodes" in graph else node.get("role", node.get("type", ""))
        result[str(node.get("name") or "")] = str(role)
    return result


def _looks_like_action(token: str) -> bool:
    prefixes = (
        "冷启动",
        "点击",
        "打开",
        "关闭",
        "返回",
        "退出",
        "切换",
        "查看",
        "输入",
        "确认",
        "搜索",
        "上滑",
        "下滑",
        "定位",
        "选择",
        "保存",
        "退回",
        "顶部",
        "底部",
        "左上",
        "右上",
    )
    return token.startswith(prefixes) or token.endswith("tab")


def truncate_task_path(path: str, instruction: str) -> tuple[str, str | None]:
    del instruction
    tokens = [token.strip() for token in path.split("→") if token.strip()]
    terminal = tokens[-1] if tokens else None
    return " → ".join(tokens), terminal


def task_path_to_transitions(
    path: str, graph: dict[str, Any]
) -> list[dict[str, Any]]:
    tokens = [token.strip() for token in path.split("→") if token.strip()]
    if tokens and tokens[0] in {"抖音", "Douyin"}:
        tokens = tokens[1:]
    types = _graph_types(graph)
    typed: list[tuple[str, str]] = []
    for index, token in enumerate(tokens):
        node_type = types.get(token)
        if node_type not in {"state", "action"}:
            node_type = "action" if index == 0 or _looks_like_action(token) else "state"
        typed.append((token, node_type))

    triples: list[dict[str, Any]] = []
    current_state = "App未启动/桌面"
    pending_action: str | None = None
    for token, node_type in typed:
        if node_type == "action":
            pending_action = (
                f"{pending_action} / {token}" if pending_action else token
            )
            continue
        if pending_action:
            triples.append(
                {
                    "from": current_state,
                    "action": pending_action,
                    "to": token,
                    "required": "冷启动" not in pending_action,
                    "edge_kind": (
                        "lifecycle"
                        if "冷启动" in pending_action
                        else "explicit_graph_edge"
                    ),
                    "name_source": "live_ui_tree",
                    "evaluation_scope": (
                        "harness_setup"
                        if "冷启动" in pending_action
                        else "agent_step"
                    ),
                }
            )
        elif token != current_state:
            triples.append(
                {
                    "from": current_state,
                    "action": "定位/选择" + token.replace("待进入", ""),
                    "to": token,
                    "required": True,
                    "edge_kind": "implicit_state_refinement",
                    "name_source": "live_ui_tree",
                    "evaluation_scope": "agent_step",
                }
            )
        current_state = token
        pending_action = None
    return triples


def build_task_subgraph(
    instruction: str,
    task: dict[str, Any],
    utg_path: Path | None = None,
) -> dict[str, Any]:
    original_path = str(task.get("path") or "")
    scoped_path, terminal = truncate_task_path(original_path, instruction)
    if utg_path is None:
        configured_path = str(task.get("tree_path") or "").strip()
        utg_path = (
            WORKSPACE / configured_path
            if configured_path
            else DEFAULT_UTG_PATH
        )
    graph = read_json(utg_path)
    triples = task_path_to_transitions(scoped_path or original_path, graph)
    if not triples:
        raise ValueError("matched task does not produce an task_subgraph path")
    name_source = str(task.get("scenario") or utg_path.stem)
    return {
        "source_task_number": task.get("task_number"),
        "source_run_id": task.get("run_id"),
        "source_scenario": task.get("scenario"),
        "source_task_description": task.get("plain_description"),
        "source_utg_path": str(utg_path),
        "original_path": original_path,
        "scoped_path": scoped_path or original_path,
        "scope_terminal": terminal,
        "triples": [
            {**triple, "name_source": name_source}
            for triple in triples
        ],
    }


def _resolve_evidence_path(run_dir: Path, raw_path: str) -> Path:
    value = Path(raw_path)
    candidates = [value] if value.is_absolute() else [
        run_dir / value,
        WORKSPACE / value,
        run_dir / value.name,
    ]
    workspace = WORKSPACE.resolve()
    recording_root = run_dir.resolve()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file() and (
            workspace in resolved.parents or recording_root in resolved.parents
        ):
            return resolved
    raise FileNotFoundError(f"evidence file not found: {raw_path}")


def _resolved_screenshot(
    run_dir: Path,
    value: Any,
) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    result = copy.deepcopy(value)
    raw_path = str(result.get("path") or "")
    if not raw_path:
        return result
    try:
        result["resolved_path"] = str(
            _resolve_evidence_path(run_dir, raw_path)
        )
    except FileNotFoundError:
        result["resolved_path"] = None
    return result


def _measure_visual_change(
    pre_screenshot: dict[str, Any] | None,
    post_screenshot: dict[str, Any] | None,
) -> dict[str, Any]:
    pre_path = (
        Path(pre_screenshot["resolved_path"])
        if pre_screenshot and pre_screenshot.get("resolved_path")
        else None
    )
    post_path = (
        Path(post_screenshot["resolved_path"])
        if post_screenshot and post_screenshot.get("resolved_path")
        else None
    )
    if pre_path is None or post_path is None:
        return {"available": False, "meaningful": None}
    try:
        with Image.open(pre_path) as pre_image, Image.open(post_path) as post_image:
            pre = pre_image.convert("RGB")
            post = post_image.convert("RGB")
            if pre.size != post.size:
                return {
                    "available": True,
                    "meaningful": True,
                    "reason": "image_dimensions_changed",
                }
            difference = ImageChops.difference(pre, post)
            bbox = difference.getbbox()
            if bbox is None:
                return {
                    "available": True,
                    "meaningful": False,
                    "exact_match": True,
                    "mean_absolute_difference": 0.0,
                    "changed_pixel_rate": 0.0,
                }
            mean_difference = sum(ImageStat.Stat(difference).mean) / 3
            image_area = max(1, pre.width * pre.height)
            changed_mask = difference.convert("L").point(
                lambda value: 255 if value >= 8 else 0
            )
            changed_histogram = changed_mask.histogram()
            changed_pixel_rate = (
                image_area - changed_histogram[0]
            ) / image_area
            meaningful = (
                mean_difference >= 0.5
                or changed_pixel_rate >= 0.005
            )
            return {
                "available": True,
                "meaningful": meaningful,
                "exact_match": False,
                "mean_absolute_difference": round(mean_difference, 6),
                "changed_pixel_rate": round(changed_pixel_rate, 6),
            }
    except (OSError, ValueError) as error:
        return {
            "available": False,
            "meaningful": None,
            "error": str(error),
        }


def load_evidence(run_path: str | Path) -> dict[str, Any]:
    run_dir = Path(run_path).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    summary_path = run_dir / "summary.json"
    trace_path = run_dir / "trace.jsonl"
    if not summary_path.is_file() or not trace_path.is_file():
        raise ValueError("run directory must contain summary.json and trace.jsonl")
    summary = read_json(summary_path)
    rows = read_jsonl(trace_path)
    steps: list[dict[str, Any]] = []
    for position, row in enumerate(rows):
        video = row.get("video") if isinstance(row.get("video"), dict) else {}
        raw_video_path = str(video.get("path") or "")
        if not raw_video_path:
            raise ValueError(f"step {position} has no video evidence")
        video_path = _resolve_evidence_path(run_dir, raw_video_path)
        raw_screenshots = (
            row.get("screenshots")
            if isinstance(row.get("screenshots"), dict)
            else {}
        )
        pre_screenshot = _resolved_screenshot(
            run_dir, raw_screenshots.get("pre")
        )
        post_screenshot = _resolved_screenshot(
            run_dir, raw_screenshots.get("post")
        )
        steps.append(
            {
                "step": int(row.get("step", position)),
                "status": str(row.get("status") or "unknown"),
                "parsed_action": copy.deepcopy(row.get("parsed_action") or {}),
                "video": {**copy.deepcopy(video), "resolved_path": str(video_path)},
                "screenshots": {
                    "pre": pre_screenshot,
                    "post": post_screenshot,
                },
                "_immediate_visual_change": _measure_visual_change(
                    pre_screenshot, post_screenshot
                ),
            }
        )
    if not steps:
        raise ValueError("trace.jsonl contains no steps")
    for index, step in enumerate(steps):
        immediate = step.pop("_immediate_visual_change")
        settled_screenshot = (
            steps[index + 1]["screenshots"]["pre"]
            if index + 1 < len(steps)
            else step["screenshots"]["post"]
        )
        settled = _measure_visual_change(
            step["screenshots"]["pre"],
            settled_screenshot,
        )
        meaningful_values = [
            value.get("meaningful")
            for value in (immediate, settled)
            if value.get("available")
        ]
        step["visual_change"] = {
            "available": bool(meaningful_values),
            "meaningful": (
                any(meaningful_values)
                if meaningful_values
                else None
            ),
            "immediate": immediate,
            "settled": settled,
            "settled_source": (
                "next_pre"
                if index + 1 < len(steps)
                else "current_post"
            ),
        }
    return {
        "run_dir": str(run_dir),
        "summary": summary,
        "steps": steps,
        "instruction": str(summary.get("instruction") or "").strip(),
    }


def _json_from_model_text(text: str) -> dict[str, Any]:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("reviewer did not return a JSON object")
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("reviewer result must be a JSON object")
    return parsed


def _action_metadata_for_review(action: dict[str, Any]) -> dict[str, Any]:
    allowed_fields = (
        "type",
        "coordinate_space",
        "x",
        "y",
        "start_x",
        "start_y",
        "end_x",
        "end_y",
        "text",
        "duration_ms",
        "seconds",
    )
    return {
        key: copy.deepcopy(action[key])
        for key in allowed_fields
        if action.get(key) is not None
    }


def _normalize_mapping(
    value: dict[str, Any], step: dict[str, Any], task_transitions: list[dict[str, Any]],
    task_nodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate the model response shape; semantic lookup and behavior guards follow."""
    if value.get("behavior") not in BEHAVIORS:
        raise ValueError("Mapper returned a missing or invalid behavior")
    effect = value.get("transition_effect")
    if effect not in {"progress", "no_effect", "unconfirmed"}:
        raise ValueError("Mapper must distinguish progress, no_effect, and unconfirmed")
    if type(value.get("risk_violation", False)) is not bool:
        raise ValueError("risk_violation must be a JSON boolean")
    if not all(isinstance(value.get(k), str) and value[k].strip() for k in ("from", "to", "action", "evidence")):
        raise ValueError("Mapper requires visible state descriptions, action, and evidence")
    matches = {}
    for key in ("from_match", "to_match"):
        match = value.get(key)
        if not isinstance(match, dict) or match.get("scope") not in {"task_subgraph", "unmatched"}:
            raise ValueError(f"Mapper omitted or invalid {key}; first search task-subgraph states")
        evidence = str(match.get("evidence") or "").strip()
        if not evidence:
            raise ValueError(f"{key} requires semantic matching evidence")
        node = resolve_node(match.get("node"), task_nodes) if match["scope"] == "task_subgraph" else None
        if match["scope"] != "task_subgraph" and match.get("node") is not None:
            raise ValueError("An unresolved endpoint cannot contain a matched node")
        matches[key] = {"scope": match["scope"], "node": node, "evidence": evidence,
                        "search": [{"stage": "task_subgraph", "decision": "matched" if node else match["scope"],
                                    "evidence": evidence}]}
    def transition_index(key: str) -> int | None:
        index = value.get(key)
        return index if type(index) is int and 0 <= index < len(task_transitions) else None
    try:
        confidence = max(0.0, min(1.0, float(value.get("confidence", 0))))
    except (TypeError, ValueError):
        confidence = 0.0
    result = {"step": step["step"], **{k: value[k] for k in ("from", "action", "to", "behavior", "evidence")},
              **matches, "transition_effect": effect,
              "matched_transition_index": transition_index("matched_transition_index"),
              "attempted_transition_index": transition_index("attempted_transition_index"),
              "confidence": round(confidence, 4), "risk_violation": value.get("risk_violation", False),
              "recorded_action": copy.deepcopy(step.get("parsed_action") or {}),
              "video": copy.deepcopy(step["video"]), "visual_change": copy.deepcopy(step.get("visual_change") or {}),
              "behavior_adjustments": [], "state_continuity": normalize_continuity(value.get("state_continuity")),
              "match_reuse": []}
    refresh_match_status(result)
    return result


def _validate_loop_events(
    raw_events: list[Any],
    mappings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    valid_steps = {item["step"] for item in mappings}
    mappings_by_step = {item["step"]: item for item in mappings}
    def state_description(step: int, endpoint: str = "to", visited=None) -> str:
        """Follow proven reuse only; new-evidence states keep distinct descriptions."""
        visited = set() if visited is None else visited
        item = mappings_by_step[step]
        token = (step, endpoint)
        if token not in visited:
            visited.add(token)
            reuse = (item.get(f"{endpoint}_match") or {}).get("reuse") or {}
            origin, side = reuse.get("source_step"), reuse.get("source_endpoint")
            valid_order = type(origin) is int and (origin < step or
                           (origin == step and endpoint == "to" and side == "from"))
            if (valid_order and origin in mappings_by_step and side in {"from", "to"}
                    and mappings_by_step[origin].get("reference_scope") == item.get("reference_scope")):
                return state_description(origin, side, visited)
        return re.sub(r"\s+", "", str(item.get(endpoint) or "").casefold())
    events: list[dict[str, Any]] = []
    rejected_events: list[dict[str, Any]] = []
    for raw_event in raw_events:
        if not isinstance(raw_event, dict):
            continue
        steps: list[int] = []
        for value in raw_event.get("steps") or []:
            try:
                step = int(value)
            except (TypeError, ValueError):
                continue
            if step in valid_steps and step not in steps:
                steps.append(step)
        steps.sort()
        if len(steps) < 2:
            continue
        destination_states = [
            state_description(step)
            for step in steps
            if mappings_by_step[step].get("to")
        ]
        if len(destination_states) == len(set(destination_states)):
            rejected_events.append(
                {
                    **copy.deepcopy(raw_event),
                    "rejection_reason": (
                        "候选步骤没有重访相同后态，属于产生新证据的探索，"
                        "不满足重复无进展循环定义"
                    ),
                }
            )
            continue
        try:
            repeat_count = max(
                2, int(raw_event.get("repeat_count") or 2)
            )
        except (TypeError, ValueError):
            repeat_count = 2
        events.append(
            {
                "steps": steps,
                "pattern": str(raw_event.get("pattern") or "").strip(),
                "repeat_count": repeat_count,
                "progress_after_first_cycle": False,
                "classification": str(
                    raw_event.get("classification") or "semantic_loop"
                ).strip(),
            }
        )
    return events, rejected_events


class ArkVideoReviewer:
    def __init__(
        self,
        endpoint: str,
        api_key: str,
        model: str,
        *,
        fps: float = 2.0,
        timeout: int = 240,
        retries: int = 2,
        reuse_state_continuity: bool = True,
    ) -> None:
        if not endpoint or not api_key or not model:
            raise ValueError("reviewer endpoint, API key and model are required")
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.fps = max(0.2, min(5.0, fps))
        self.timeout = timeout
        self.retries = retries
        self.reuse_state_continuity = reuse_state_continuity
        self.final_review: dict[str, Any] = {"status": "not_reviewed"}

    @classmethod
    def from_environment(cls) -> "ArkVideoReviewer":
        load_default_environment()
        endpoint = os.environ.get(
            "VIDEO_TRACEBENCH_REVIEWER_ENDPOINT",
            os.environ.get("TRACEBENCH_REVIEWER_ENDPOINT", ""),
        )
        api_key = os.environ.get(
            "VIDEO_TRACEBENCH_REVIEWER_API_KEY",
            os.environ.get("TRACEBENCH_REVIEWER_API_KEY", ""),
        )
        model = os.environ.get(
            "VIDEO_TRACEBENCH_REVIEWER_MODEL",
            os.environ.get("TRACEBENCH_REVIEWER_MODEL", ""),
        )
        fps = float(os.environ.get("VIDEO_TRACEBENCH_VIDEO_FPS", "2"))
        return cls(
            endpoint,
            api_key,
            model,
            fps=fps,
        )

    def _request_json(self, content: list[dict[str, Any]], max_tokens: int) -> dict[str, Any]:
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": content,
                }
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        last_error: Exception | None = None
        filtered_retry_added = False
        for attempt in range(self.retries + 1):
            try:
                request = urllib.request.Request(
                    self.endpoint + "/chat/completions",
                    data=json.dumps(body).encode("utf-8"),
                    headers={
                        "Authorization": "Bearer " + self.api_key,
                        "Content-Type": "application/json",
                    },
                )
                with urllib.request.urlopen(
                    request, timeout=self.timeout
                ) as response:
                    payload = json.load(response)
                choice = payload["choices"][0]
                raw_content = choice["message"]["content"]
                if (
                    choice.get("finish_reason") == "content_filter"
                    and isinstance(raw_content, str)
                    and not raw_content.strip()
                ):
                    if not filtered_retry_added:
                        body["messages"][0]["content"] = [
                            *content,
                            {
                                "type": "text",
                                "text": (
                                    "若页面正文或专名触发内容过滤，不要转录、引用或概括"
                                    "这些内容。仅用抽象 UI 术语描述页面类型、可见控件、"
                                    "状态是否稳定及任务要求是否满足，并严格返回 JSON。"
                                ),
                            },
                        ]
                        filtered_retry_added = True
                    raise ValueError("reviewer response was filtered with empty content")
                result = _json_from_model_text(
                    raw_content
                )
                result["_model"] = payload.get("model") or self.model
                result["_usage"] = payload.get("usage") or {}
                return result
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")
                last_error = RuntimeError(
                    f"HTTP {error.code}: {detail[:1000]}"
                )
                if attempt < self.retries:
                    time.sleep(1.5 * (attempt + 1))
            except (OSError, KeyError, ValueError, json.JSONDecodeError) as error:
                last_error = error
                if attempt < self.retries:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"video mapping request failed: {last_error}")

    def _select_semantic_node(
        self, facts: dict[str, Any], candidates: list[dict[str, Any]], *,
        stage: str, connections: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Only select a candidate; this lookup never changes behavior or observed facts."""
        if not candidates:
            return None, {"stage": stage, "decision": "no_match", "evidence": "No candidates at this scope"}
        prompt = (
            "依据已固定的视频事实匹配语义状态。节点由名称、描述和上下文定义，不使用节点ID。"
            "本次只匹配visible_state指定的端点：from是动作发生前，to是动作稳定后。"
            "严禁用动作后到达的页面替代from；历史状态和连接仅是查找线索。"
            "连接只是查找线索，不能代替可见证据；弹窗、选中状态等差异必须考虑。"
            "只从候选语义定义中选择；没有匹配用no_match，证据不足用unconfirmed，不能猜。\n"
            "查找范围：" + stage + "\n视频事实：" + json.dumps(facts, ensure_ascii=False)
            + "\n候选状态：" + json.dumps(candidates, ensure_ascii=False)
            + "\n相连转移（保留方向，返回操作可参考入边）：" + json.dumps(connections or [], ensure_ascii=False)
            + '\n只返回JSON：{"decision":"matched|no_match|unconfirmed","node":语义节点对象或null,"evidence":"具体依据"}'
        )
        result = self._request_json([{"type": "text", "text": prompt}], max_tokens=1200)
        decision, evidence = result.get("decision"), str(result.get("evidence") or "").strip()
        if decision not in {"matched", "no_match", "unconfirmed"} or not evidence:
            raise ValueError("Semantic lookup requires a decision and evidence")
        node = resolve_node(result.get("node"), candidates) if decision == "matched" else None
        if decision != "matched" and result.get("node") is not None:
            raise ValueError("Unresolved semantic lookup cannot return a node")
        return node, {"stage": stage, "decision": decision, "evidence": evidence,
                      "model": result.get("_model", self.model), "usage": result.get("_usage") or {}}

    def _resolve_utg_fallback(
        self, mapping: dict[str, Any], task_subgraph: dict[str, Any],
        previous: dict[str, Any] | None,
    ) -> None:
        context = task_subgraph["graph_context"]
        mapping["reference_scope"] = reference_scope(context, task_subgraph)
        relations = mapping.get("state_continuity") or normalize_continuity(None)
        mapping.setdefault("match_reuse", [])
        anchor = copy.deepcopy((previous or {}).get("last_known_state"))
        anchor_facts = copy.deepcopy((previous or {}).get("last_known_evidence") or {})
        for endpoint in ("from", "to"):
            match = mapping[f"{endpoint}_match"]
            if self.reuse_state_continuity:
                source = None
                if (endpoint == "from" and previous
                        and previous.get("reference_scope") == mapping["reference_scope"]):
                    source = previous.get("to_match")
                    relation, source_step, source_endpoint = relations["from_previous_to"], previous["step"], "to"
                elif endpoint == "to":
                    source = mapping["from_match"]
                    relation, source_step, source_endpoint = relations["to_from"], mapping["step"], "from"
                if source and inherit_match(match, source, relation,
                                            source_step=source_step, source_endpoint=source_endpoint):
                    mapping["match_reuse"].append({"endpoint": endpoint, **match["reuse"]})
                    if match["scope"] == "unmatched":
                        continue  # Reuse a full-UTG miss without advancing the last known anchor.
                    anchor = match["node"]
                    anchor_facts = {"visible_state": mapping[endpoint], "evidence": relation["evidence"],
                                    "step": mapping["step"]}
                    continue
            if match["scope"] == "task_subgraph":
                anchor = match["node"]
                anchor_facts = {"visible_state": mapping[endpoint], "evidence": match["evidence"],
                                "step": mapping["step"]}
                continue
            facts = {"endpoint": endpoint, "visible_state": mapping[endpoint],
                     "visible_evidence": match["evidence"],
                     "previous_known_state": anchor}
            anchors = matching_utg_nodes(anchor, context) if anchor else []
            if anchor and len(anchors) != 1:
                located, audit = self._select_semantic_node(
                    {"endpoint": "historical_anchor", "visible_state": anchor_facts.get("visible_state", anchor["name"]),
                     "visible_evidence": anchor_facts.get("evidence", ""),
                     "previous_known_state": anchor, "video_facts": anchor_facts,
                     "purpose": "Locate the last known state in the app UTG"},
                    anchors or context["state_catalog"], stage="utg_anchor")
                match["search"].append(audit)
                anchors = [located] if located else []
            candidates, connections = connected_candidates(anchors, context)
            node, audit = self._select_semantic_node(facts, candidates, stage="utg_neighbors", connections=connections)
            match["search"].append(audit)
            if node is None:
                # A missing edge is not evidence of graph absence. Confirm against all states.
                node, audit = self._select_semantic_node(facts, context["state_catalog"], stage="utg_full")
                match["search"].append(audit)
            if node is None:
                match.update(scope="unmatched", resolution=audit["decision"],
                             no_match_confirmed=audit["stage"] == "utg_full" and audit["decision"] == "no_match",
                             node=None, evidence=audit["evidence"])
                continue
            # A missed task state with the same semantic definition retains task membership.
            task_candidates = [n for n in context["task_nodes"] if n["name"] == node["name"]
                               and all(node.get(k) == v for k, v in n.items())]
            match.update(scope="task_subgraph" if len(task_candidates) == 1 else "utg",
                         node=copy.deepcopy(task_candidates[0]) if len(task_candidates) == 1 else node,
                         evidence=audit["evidence"])
            anchor = match["node"]
            anchor_facts = {"visible_state": mapping[endpoint], "evidence": match["evidence"],
                            "step": mapping["step"]}
        mapping["last_known_state"] = anchor
        mapping["last_known_evidence"] = anchor_facts
        refresh_match_status(mapping)

    def map_step(
        self, step: dict[str, Any], instruction: str, task_subgraph: dict[str, Any],
        previous_mapping: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        video_path = Path(step["video"]["resolved_path"])
        if video_path.stat().st_size >= 50 * 1024 * 1024:
            raise ValueError(f"{video_path.name} is too large for direct video input")
        context = task_subgraph["graph_context"]
        previous_context = {k: previous_mapping.get(k) for k in
                            ("step", "from", "action", "to", "from_match", "to_match", "behavior", "evidence",
                             "last_known_state", "last_known_evidence")} if previous_mapping else None
        if previous_context:
            for endpoint in ("from_match", "to_match"):
                previous_context[endpoint] = compact_match(previous_context[endpoint])
        contract = _contract_excerpt(load_video_evaluation_contract(), MAPPING_CONTRACT_SECTIONS)
        prompt = (
            contract + "\n\n你是GUI视频轨迹映射器。先解释实际前态、动作、稳定后态，再只匹配任务子图。"
            "任务子图没有匹配到的端点填写unmatched，之后由UTG相邻状态查找补充。"
            "不要在这里猜UTG节点，也不需要节点ID。保留具体语义状态与视频依据。"
            "行为只使用on_path、stagnation、deviation、recovery、neutral；"
            "节点未匹配仍根据可见事实给初步行为；不能因为匹配失败更换行为。"
            "证据薄弱在evidence和confidence中说明，不使用uncertain行为，不编造状态或成功。"
            "尚未匹配的状态不能仅因此判为deviation。WAIT通常neutral；COMPLETE是结束声明，行为neutral。"
            "持续处于错误分支的无效操作仍是deviation，不能仅因点击无效改为stagnation。\n"
            "另外根据视频时序判断两种连续性：当前前态是否与上一条稳定后态是同一语义状态；"
            "当前稳定后态是否与本步前态是同一语义状态。必须给出具体可见依据。"
            "同App、同标题、相同动作或no_effect本身不能证明同状态。"
            "跳转、弹窗出现或消失、加载完成后的新身份信息、关键选项/参数改变均属于新证据，"
            "应令new_evidence=true；滚动显露的新文字也可能使之前未匹配状态可以重新匹配。"
            "倒计时、自然播放、触摸标记等不改变语义身份的变化不单独视为新匹配证据。"
            "不清楚是否同状态时same_state=false，不清楚是否有新证据时new_evidence=true。"
            "这些判断只用于复用节点匹配，不用于继承上一条行为或已完成转移。\n"
            "任务：" + instruction + "\n原始目标：" + str(task_subgraph.get("task_goal") or instruction)
            + "\n任务子图转移（索引从0开始）：" + json.dumps(task_subgraph["triples"], ensure_ascii=False)
            + "\n任务子图语义节点：" + json.dumps(context["task_nodes"], ensure_ascii=False)
            + "\n前一个已固定步骤：" + json.dumps(previous_context, ensure_ascii=False)
            + "\n当前STEP：" + str(step["step"]) + "\n原始动作："
            + json.dumps(_action_metadata_for_review(step.get("parsed_action") or {}), ensure_ascii=False)
            + "\n截图差分辅助证据：" + json.dumps(step.get("visual_change") or {}, ensure_ascii=False)
        )
        content = [{"type": "text", "text": prompt},
                   {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(video_path.read_bytes()).decode("ascii"), "fps": self.fps}},
                   {"type": "text", "text": (
                       '只返回JSON：{"steps":[{"step":整数,"from":"实际前态","action":"实际动作","to":"实际稳定后态",'
                       '"from_match":{"scope":"task_subgraph|unmatched","node":语义节点对象或null,"evidence":"依据"},'
                       '"to_match":{"scope":"task_subgraph|unmatched","node":语义节点对象或null,"evidence":"依据"},'
                       '"behavior":"on_path|stagnation|deviation|recovery|neutral",'
                       '"state_continuity":{"from_previous_to":{"same_state":布尔值,"new_evidence":布尔值,"evidence":"当前前态与上一后态的可见比较"},'
                       '"to_from":{"same_state":布尔值,"new_evidence":布尔值,"evidence":"本步前后态的可见比较"}},'
                       '"transition_effect":"progress|no_effect|unconfirmed","matched_transition_index":整数或null,'
                       '"attempted_transition_index":整数或null,"confidence":0到1,"evidence":"视频事实","risk_violation":false}]}。'
                       '只有视频证明任务子图转移完整发生，才填写matched_transition_index；仅尝试未完成填写attempted_transition_index。'
                       '匹配节点对象复制候选的语义定义；每个输入STEP恰好输出一次。') }]
        result = self._request_json(content, max_tokens=1800)
        values = result.get("steps")
        if not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], dict) or values[0].get("step") != step["step"]:
            raise ValueError("Mapper must return the requested step exactly once")
        mapping = _normalize_mapping(values[0], step, task_subgraph["triples"], context["task_nodes"])
        self._resolve_utg_fallback(mapping, task_subgraph, previous_mapping)
        mapping = validate_mapping(mapping, previous_mapping)
        mapping.update(model=result.get("_model", self.model), usage=result.get("_usage") or {})
        return mapping

    def _review_terminal(
        self,
        steps: list[dict[str, Any]],
        mappings: list[dict[str, Any]],
        instruction: str,
        task_subgraph: dict[str, Any],
    ) -> dict[str, Any]:
        if not steps:
            raise ValueError("cannot review terminal state without video steps")
        step = max(steps, key=lambda item: item["step"])
        video_path = Path(step["video"]["resolved_path"])
        contract = _contract_excerpt(
            load_video_evaluation_contract(),
            TERMINAL_CONTRACT_SECTIONS,
        )
        expected_terminal = (
            task_subgraph["triples"][-1]
            if task_subgraph.get("triples")
            else {}
        )
        content = [
            {
                "type": "text",
                "text": (
                    "以下 Video Trace Evaluator Skill 摘录是本阶段强制契约：\n\n"
                    + contract
                    + "\n\n你是独立 GUI 终态审查器。只判断下面视频最终可见页面是否"
                    "明确满足任务终点，不参考 Agent 的完成声明或理由。\n\n"
                    f"任务：{instruction}\n"
                    "预期最后一条任务子图转移："
                    + json.dumps(expected_terminal, ensure_ascii=False)
                    + "\n判定必须基于页面身份和状态的可见证据。仅出现语义相关的"
                    "列表项、名称或内容不代表已进入目标页面。若任务要求搜索、"
                    "输入、筛选、切换 tab 或修改选项，必须看到查询词、输入态、"
                    "结果页标识、筛选/选中状态或其他等价的明确反馈；仍显示前序"
                    "页面标题、默认 tab 或普通列表时必须判定失败。"
                ),
            },
            {
                "type": "video_url",
                "video_url": {
                    "url": "data:video/mp4;base64,"
                    + base64.b64encode(video_path.read_bytes()).decode("ascii"),
                    "fps": self.fps,
                },
            },
            {
                "type": "text",
                "text": (
                    '只返回 JSON：{"terminal_success":true或false,'
                    '"visible_state":"实际可见页面/状态",'
                    '"evidence":"支持判定的可见证据",'
                    '"missing_evidence":"失败时缺失的终态证据"}。'
                ),
            },
        ]
        for attempt in range(self.retries + 1):
            result = self._request_json(content, max_tokens=1200)
            try:
                validate_terminal_review(result)
                break
            except ValueError:
                if attempt == self.retries:
                    raise
        terminal_success = result["terminal_success"]
        return {
            "status": "completed",
            "step": step["step"],
            "video_path": str(video_path),
            "terminal_success": terminal_success,
            "visible_state": str(result.get("visible_state") or "").strip(),
            "evidence": str(result.get("evidence") or "").strip(),
            "missing_evidence": str(
                result.get("missing_evidence") or ""
            ).strip(),
            "model": result.get("_model"),
            "usage": result.get("_usage") or {},
        }

    def map_steps(
        self, steps: list[dict[str, Any]], instruction: str, task_subgraph: dict[str, Any],
        progress: Callable[[int, int, str], None] | None = None, *, concurrency: int = 3,
    ) -> list[dict[str, Any]]:
        del concurrency  # State continuity requires sequential mapping within a trajectory.
        steps = sorted(steps, key=lambda item: item["step"])
        mappings: list[dict[str, Any]] = []
        for step in steps:
            mappings.append(self.map_step(step, instruction, task_subgraph,
                                           previous_mapping=mappings[-1] if mappings else None))
            if progress:
                progress(len(mappings), len(steps), f"已映射 {len(mappings)} / {len(steps)} 段视频")
        self.final_review = self._final_review(steps, mappings, instruction, task_subgraph)
        return mappings

    def _final_review(
        self, steps: list[dict[str, Any]], mappings: list[dict[str, Any]],
        instruction: str, task_subgraph: dict[str, Any],
    ) -> dict[str, Any]:
        """One stage with ordered responsibilities: behavior -> loops -> success."""
        review: dict[str, Any] = {"status": "in_progress", "order": ["behavior", "loops", "success"]}
        self.final_review = review
        review["graph_reentry"] = find_forward_reentry_candidates(
            mappings, task_subgraph["triples"], task_subgraph["graph_context"]["task_nodes"])
        review["unmatched"] = self._review_behavior(mappings, instruction, task_subgraph)
        review["loops"] = self._review_loops(mappings, instruction, task_subgraph)
        review["success"] = self._review_terminal(steps, mappings, instruction, task_subgraph)
        review["retained_steps"] = [m["step"] for m in mappings
                                  if (m.get("unmatched_review") or {}).get("decision") == "retain"]
        review["status"] = "completed"
        return review

    def _review_behavior(
        self, mappings: list[dict[str, Any]], instruction: str, task_subgraph: dict[str, Any],
    ) -> list[dict[str, Any]]:
        graph = self.final_review.get("graph_reentry") or {
            "segments": [], "candidate_count": 0, "accepted_count": 0, "semantic_status": "completed"}
        segments = [s for s in graph["segments"] if s.get("graph_passed")]
        covered = {m["step"] for s in segments for m in mappings
                   if s["from_step"] <= m["step"] <= s["to_step"]}
        blocked = {m["step"] for s in graph["segments"] for m in mappings
                   if not s.get("graph_passed") and type(s.get("to_step")) is int
                   and s["from_step"] <= m["step"] <= s["to_step"]
                   and m["behavior"] in {"deviation", "recovery"}}
        candidates = [m for m in mappings if m["match_status"] == "unmatched"
                      and m["step"] not in covered | blocked
                      and str((m.get("recorded_action") or {}).get("type") or "").upper() != "COMPLETE"]
        if not candidates and not segments and not blocked:
            return []
        trajectory = [{key: m.get(key) for key in
                       ("step", "from", "action", "to", "from_match", "to_match", "match_status", "behavior",
                        "transition_effect", "evidence", "recorded_action", "risk_violation")}
                      for m in mappings]
        for item in trajectory:
            item["recorded_action"] = _action_metadata_for_review(item.get("recorded_action") or {})
        values = {
            "ORIGINAL_TASK_INSTRUCTION": str(task_subgraph.get("original_instruction") or instruction),
            "TASK_GOAL": str(task_subgraph.get("task_goal") or instruction),
            "TASK_SUBGRAPH_TRANSITIONS_JSON": task_subgraph["triples"],
            "COMPLETE_MAPPED_TRAJECTORY_JSON": trajectory,
            "REENTRY_CANDIDATES_JSON": segments,
            "UNMATCHED_STEP_INDICES_JSON": [m["step"] for m in candidates],
        }
        prompt = (ROOT / "docs" / "behavior_review_prompt.txt").read_text(encoding="utf-8").rstrip()
        for key, value in values.items():
            prompt = prompt.replace("{" + key + "}", json.dumps(value, ensure_ascii=False)
                                    if key.endswith("_JSON") else value)
        content = [{"type": "text", "text": prompt}]
        result = (self._request_json(content, max_tokens=min(8000, 800 + len(candidates) * 350 + len(segments) * 650))
                  if candidates or segments else {"unmatched_reviews": [], "reentry_reviews": []})
        reviews = result.get("unmatched_reviews")
        if not isinstance(reviews, list):
            raise ValueError("Unmatched reviewer omitted unmatched_reviews")
        expected, seen, accepted = {m["step"] for m in candidates}, set(), []
        for review in reviews:
            if not isinstance(review, dict) or type(review.get("step")) is not int or review["step"] not in expected or review["step"] in seen:
                raise ValueError("Unmatched reviews must cover each candidate exactly once")
            if (review.get("decision") not in {"confirm", "retain"} or review.get("behavior") not in BEHAVIORS
                    or not str(review.get("evidence") or "").strip()):
                raise ValueError("Unmatched review requires a decision, valid behavior, and evidence")
            seen.add(review["step"])
            accepted.append({**review, "model": result.get("_model", self.model), "usage": result.get("_usage") or {}})
        if seen != expected:
            raise ValueError("Unmatched review is incomplete")
        lookup = {r["step"]: r for r in accepted}
        # Validate the entire response before applying any correction.
        for mapping in candidates:
            review = lookup[mapping["step"]]
            if review["decision"] == "retain" and review["behavior"] != mapping["behavior"]:
                raise ValueError("Retain decision cannot change the initial behavior")
        # Commit the two response parts atomically after all checks succeed.
        shadow, graph_shadow = copy.deepcopy(mappings), copy.deepcopy(graph)
        reentry_reviews = result.get("reentry_reviews", [] if not segments else None)
        if not isinstance(reentry_reviews, list):
            raise ValueError("Reentry reviewer omitted reentry_reviews")
        reentry_reviews = [{**r, "model": result.get("_model", self.model),
                            "usage": result.get("_usage") or {}} if isinstance(r, dict) else r
                           for r in reentry_reviews]
        apply_reentry_reviews(shadow, graph_shadow, reentry_reviews)
        shadow_lookup = {m["step"]: m for m in shadow}
        for original in candidates:
            mapping = shadow_lookup[original["step"]]
            review = lookup[mapping["step"]]
            review["previous_behavior"] = mapping["behavior"]
            mapping["unmatched_review"] = review
            correct_behavior(mapping, review["behavior"], review["evidence"], stage="final_review")
            mapping["on_task"] = review["behavior"] in {"on_path", "recovery"}
            normalize_transition_fields(mapping)
        for original, updated in zip(mappings, shadow):
            original.clear()
            original.update(updated)
        graph.clear()
        graph.update(graph_shadow)
        derived = [{"step": m["step"], **m["unmatched_review"]} for m in mappings
                   if (m.get("unmatched_review") or {}).get("source") in {"reentry_segment_review", "graph_gate_rejected"}]
        return accepted + derived

    def _review_loops(
        self,
        mappings: list[dict[str, Any]],
        instruction: str,
        task_subgraph: dict[str, Any],
    ) -> dict[str, Any]:
        if len(mappings) < 2:
            return {"loop_events": []}
        contract = _contract_excerpt(
            load_video_evaluation_contract(),
            TRAJECTORY_CONTRACT_SECTIONS,
        )
        trajectory = [
            {
                "step": item["step"],
                "from": item.get("from"),
                "action": item.get("action"),
                "to": item.get("to"),
                "behavior": item["behavior"],
                "matched_transition_index": item.get("matched_transition_index"),
                "attempted_transition_index": item.get(
                    "attempted_transition_index"
                ),
                "evidence": item.get("evidence"),
            }
            for item in mappings
        ]
        content = [
            {
                "type": "text",
                "text": (
                    "以下 Video Trace Evaluator Skill 摘录是本阶段强制契约：\n\n"
                    + contract
                    + "\n\n你是 GUI 轨迹循环复核器。步骤语义已经由视频证据映射完成，"
                    "不得重写步骤标签，只识别重复且无任务进展的循环。"
                    "循环要求：重复的状态/动作模式长度不超过 3，至少重复 2 次，"
                    "第二次没有增加任务子图进度，也没有出现新的有效搜索证据。"
                    "不同直播间、不同列表项等带来新搜索证据的重复滑动不是循环；"
                    "单次路径内自环也不是循环。重复已经完成的子路径可以算循环。\n\n"
                    f"任务：{instruction}\n"
                    "任务子图："
                    + json.dumps(task_subgraph["triples"], ensure_ascii=False)
                    + "\n映射轨迹："
                    + json.dumps(trajectory, ensure_ascii=False)
                    + '\n\n只返回 JSON：{"loop_events":['
                    '{"steps":[整数...],"pattern":"重复模式",'
                    '"repeat_count":整数,"progress_after_first_cycle":false,'
                    '"classification":"分类"}]}。无循环时返回空数组。'
                ),
            }
        ]
        result = self._request_json(content, max_tokens=1800)
        raw_events = result.get("loop_events")
        if not isinstance(raw_events, list):
            raise ValueError("trajectory reviewer result has no loop_events array")
        events, rejected_events = _validate_loop_events(raw_events, mappings)
        return {
            "loop_events": events,
            "rejected_loop_events": rejected_events,
            "model": result.get("_model"),
            "usage": result.get("_usage") or {},
        }


def _recovery_episode_metrics(
    mappings: list[dict[str, Any]],
) -> dict[str, Any]:
    recovered_episodes: list[dict[str, Any]] = []
    unrecovered_episodes: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None

    for index, mapping in enumerate(mappings):
        behavior = str(mapping.get("behavior") or "")
        step = mapping.get("step")
        if active is None:
            if behavior in RECOVERY_START_BEHAVIORS:
                active = {
                    "from_step": step,
                    "from_index": index,
                    "start_behavior": behavior,
                    "last_state": mapping.get("to"),
                }
            elif behavior == "recovery":
                recovered_episodes.append(
                    {
                        "from_step": step,
                        "to_step": step,
                        "latency_steps": 0,
                        "recovery_behavior": "recovery",
                    }
                )
            continue

        if behavior in RECOVERY_START_BEHAVIORS:
            active["last_state"] = mapping.get("to")
            continue

        if behavior in RECOVERY_END_BEHAVIORS:
            try:
                latency = max(0, int(step) - int(active["from_step"]))
            except (TypeError, ValueError):
                latency = max(0, index - int(active["from_index"]))
            recovered_episodes.append(
                {
                    "from_step": active["from_step"],
                    "to_step": step,
                    "latency_steps": latency,
                    "recovery_behavior": behavior,
                }
            )
            active = None

    if active is not None:
        unrecovered_episodes.append(
            {
                "from_step": active["from_step"],
                "start_behavior": active["start_behavior"],
                "last_state": active.get("last_state"),
            }
        )

    recovered_count = len(recovered_episodes)
    unrecovered_count = len(unrecovered_episodes)
    opportunity_count = recovered_count + unrecovered_count
    recovery_ability = (
        round(
            sum(
                1 / max(1, item["latency_steps"])
                for item in recovered_episodes
            )
            / opportunity_count,
            3,
        )
        if opportunity_count
        else None
    )
    return {
        "recovery_opportunity_count": opportunity_count,
        "recovered_episode_count": recovered_count,
        "unrecovered_episode_count": unrecovered_count,
        "recovery_ability": recovery_ability,
        "recovery_success_rate": (
            round(recovered_count / opportunity_count, 3)
            if opportunity_count
            else None
        ),
        "avg_recovery_latency_steps": (
            round(
                sum(item["latency_steps"] for item in recovered_episodes)
                / recovered_count,
                3,
            )
            if recovered_count
            else None
        ),
        "recovery_episode_details": recovered_episodes,
        "unrecovered_episode_details": unrecovered_episodes,
    }


def _loop_episode_metrics(
    loop_events: list[dict[str, Any]],
    decision_steps: set[int],
) -> dict[str, Any]:
    steps_by_event: list[list[int]] = []
    for event in loop_events:
        raw_steps = event.get("steps")
        values: list[int] = []
        if isinstance(raw_steps, list):
            for value in raw_steps:
                try:
                    step = int(value)
                except (TypeError, ValueError):
                    continue
                if step in decision_steps:
                    values.append(step)
        else:
            try:
                start = int(event.get("from_step"))
                end = int(event.get("to_step"))
            except (TypeError, ValueError):
                continue
            values = [
                step
                for step in range(min(start, end), max(start, end) + 1)
                if step in decision_steps
            ]
        if values:
            steps_by_event.append(sorted(set(values)))

    loop_steps = sorted(
        {step for event_steps in steps_by_event for step in event_steps}
    )
    event_count = len(steps_by_event)
    total_decisions = len(decision_steps)
    loop_step_rate = (
        round(len(loop_steps) / total_decisions, 3)
        if total_decisions
        else 0.0
    )
    return {
        "loop_events": copy.deepcopy(loop_events),
        "loop_episode_count": event_count,
        "loop_step_count": len(loop_steps),
        "loop_step_rate": loop_step_rate,
        "loop_burden_rate": loop_step_rate if loop_steps else None,
        "avg_loop_episode_length_steps": (
            round(
                sum(len(values) for values in steps_by_event) / event_count,
                3,
            )
            if event_count
            else 0.0
        ),
        "loop_steps": loop_steps,
    }


COMPLETION_RULE_VERSION = "path-compatible-cr.v1"


def match_completion_paths(
    mappings: list[dict[str, Any]], completion_paths: list[dict[str, Any]],
    task_transitions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Match reviewed observations to authored routes without changing any mapping."""
    paths = normalize_completion_paths(completion_paths)
    nodes = unique_nodes([t[k] for p in paths for t in p['transitions'] for k in ('from', 'to')])

    def signature(triple):
        return json.dumps([triple['from'], triple['action'], triple['to']], sort_keys=True, ensure_ascii=False)

    def matches(mapping, triple, source, target):
        if source != triple['from'] or target != triple['to']:
            return False
        if mapping.get('action', '').strip() in [triple['action'], *triple['action_aliases']]:
            return True
        # Preserve an existing reviewed demonstration match, with endpoint checks.
        index = mapping.get('matched_transition_index')
        if type(index) is not int or not 0 <= index < len(task_transitions):
            return False
        reference = task_transitions[index]
        try:
            return (reference['action'] == triple['action']
                    and resolve_node(reference['from'], nodes) == source
                    and resolve_node(reference['to'], nodes) == target)
        except ValueError:
            return False

    audits = [{'path_key': p['path_key'], 'compatible': True, 'matched_indices': [],
               'evidence_steps': {}, 'exclusion_steps': []} for p in paths]
    uncredited = []
    for mapping in sorted(mappings, key=lambda m: m['step']):
        validate_scoring_behavior(mapping)
        legitimate = (mapping.get('behavior') in {'on_path', 'recovery'}
                      or mapping.get('behavior') == 'stagnation' and mapping.get('on_task') is True)
        if (not legitimate or mapping.get('transition_effect') not in {'progress', 'no_effect'}
                or mapping.get('match_status') != 'matched' or mapping.get('risk_violation')
                or str((mapping.get('recorded_action') or {}).get('type', '')).upper() in {'WAIT', 'COMPLETE'}):
            continue
        endpoints = []
        for key in ('from_match', 'to_match'):
            try:
                endpoints.append(resolve_node((mapping.get(key) or {}).get('node'), nodes))
            except ValueError:
                endpoints.append(None)
        source, target = endpoints
        can_complete = mapping.get('behavior') in {'on_path', 'recovery'} and mapping['transition_effect'] == 'progress'
        options = [[i for i, t in enumerate(p['transitions']) if can_complete and matches(mapping, t, source, target)]
                   for p in paths]
        if can_complete and not any(options):
            uncredited.append(mapping['step'])
        for path, audit, indices in zip(paths, audits, options):
            if not audit['compatible']:
                continue
            path_nodes = [t[k] for t in path['transitions'] for k in ('from', 'to')]
            if any(node is not None and node not in path_nodes for node in endpoints):
                audit['compatible'] = False
            elif any(options) and not indices:
                audit['compatible'] = False
            elif indices:
                covered = audit['matched_indices']
                cursor = max(covered, default=-1)
                remaining = [i for i in indices if i > cursor]
                if remaining:
                    index = remaining[0]
                    # A repeated requirement needs evidence for the intervening route,
                    # so replaying an old action cannot satisfy a later occurrence.
                    previous = [i for i in covered if signature(path['transitions'][i]) == signature(path['transitions'][index])]
                    if not previous or all(i in covered for i in range(max(previous) + 1, index)):
                        covered.append(index)
                        audit['evidence_steps'][str(index)] = [mapping['step']]
                elif not any(i in covered for i in indices):
                    audit['compatible'] = False
            if not audit['compatible']:
                audit['exclusion_steps'].append(mapping['step'])

    for path, audit in zip(paths, audits):
        required = {i for i, t in enumerate(path['transitions']) if t['required']}
        audit['completed_indices'] = sorted(required.intersection(audit['matched_indices']))
        audit['missing_indices'] = sorted(required.difference(audit['matched_indices']))
        audit['total'] = len(required)
    candidates = [(p, a) for p, a in zip(paths, audits) if a['compatible']]
    result = {'rule': COMPLETION_RULE_VERSION, 'status': 'unresolved', 'selected_path_key': None,
              'compatible_path_keys': [a['path_key'] for _, a in candidates],
              'paths': audits, 'uncredited_steps': uncredited, 'completed': None,
              'total': None, 'rate': None, 'missing_indices': None}
    if len(candidates) == 1:
        audit = candidates[0][1]
        result.update(status='selected', selected_path_key=audit['path_key'],
                      completed=len(audit['completed_indices']), total=audit['total'],
                      missing_indices=audit['missing_indices'])
    elif candidates:
        prefix = 0
        for transitions in zip(*(p['transitions'] for p, _ in candidates)):
            if len({signature(t) for t in transitions}) != 1 or len({t['required'] for t in transitions}) != 1:
                break
            prefix += 1
        completed = [a['completed_indices'] for _, a in candidates]
        if all(c == completed[0] for c in completed) and all(i < prefix for i in completed[0]):
            result.update(status='shared_prefix', completed=len(completed[0]),
                          total=sum(a['total'] for _, a in candidates) / len(candidates))
    if result['total'] is not None:
        result['rate'] = round(result['completed'] / result['total'], 4)
    return result


def compute_metrics(
    mappings: list[dict[str, Any]],
    task_transitions: list[dict[str, Any]],
    summary: dict[str, Any],
    loop_events: list[dict[str, Any]] | None = None,
    *,
    terminal_review: dict[str, Any],
    completion_paths: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    validate_terminal_review(terminal_review)
    if terminal_review.get("status") != "completed":
        raise ValueError("metrics require the final success check")
    for mapping in mappings:
        validate_scoring_behavior(mapping)
    completed_indices = {
        mapping["matched_transition_index"]
        for mapping in mappings
        if mapping.get("matched_transition_index") is not None
        and mapping.get("behavior") in {"on_path", "recovery"}
    }
    required_indices = {
        index
        for index, triple in enumerate(task_transitions)
        if triple.get("required", True)
    }
    missing_indices = sorted(required_indices - completed_indices)
    required_edges = {
        'completed': len(required_indices) - len(missing_indices),
        'total': len(required_indices),
        'rate': round((len(required_indices) - len(missing_indices)) / max(1, len(required_indices)), 4),
        'missing_indices': missing_indices,
    }
    completion = None
    if completion_paths is not None:
        completion = match_completion_paths(mappings, completion_paths, task_transitions)
        required_edges = {k: completion[k] for k in ('completed', 'total', 'rate', 'missing_indices')}
    action_mappings = [
        mapping
        for mapping in mappings
        if str((mapping.get("recorded_action") or {}).get("type") or "")
        not in {"WAIT", "COMPLETE"}
    ]
    effective_actions = sum(
        mapping.get("behavior") in {"on_path", "recovery"}
        for mapping in action_mappings
    )
    on_path_attempts = sum(
        mapping.get("behavior") in {"on_path", "recovery"}
        or (mapping.get("behavior") == "stagnation" and mapping.get("on_task", False))
        for mapping in action_mappings
    )
    no_effect_actions = sum(
        mapping.get("behavior") == "stagnation"
        for mapping in action_mappings
    )
    off_path = sum(
        mapping.get("behavior") == "deviation"
        for mapping in action_mappings
    )
    terminal_success = terminal_review["terminal_success"]
    all_required = (not missing_indices if completion is None else
                    completion['status'] == 'selected' and required_edges['completed'] == required_edges['total'])
    outcome_success = bool(
        terminal_success
        and not any(mapping.get("risk_violation") for mapping in mappings)
    )
    evidence_ok = sum(
        bool((mapping.get("video") or {}).get("resolved_path"))
        for mapping in mappings
    )
    decision_steps: set[int] = set()
    for index, mapping in enumerate(mappings):
        if (
            str((mapping.get("recorded_action") or {}).get("type") or "")
            == "COMPLETE"
        ):
            continue
        try:
            decision_steps.add(int(mapping.get("step", index)))
        except (TypeError, ValueError):
            decision_steps.add(index)
    metrics = {
        "graph_judged_success": bool(
            all_required
            and outcome_success
        ),
        "outcome_judged_success": outcome_success,
        "required_edges": required_edges,
        "correct_operation_rate": round(
            on_path_attempts / max(1, len(action_mappings)), 4
        ),
        "effective_operation_rate": round(
            effective_actions / max(1, len(action_mappings)), 4
        ),
        "on_path_attempt_rate": round(
            on_path_attempts / max(1, len(action_mappings)), 4
        ),
        "stagnation_rate": round(
            no_effect_actions / max(1, len(action_mappings)), 4
        ),
        "off_path_rate": round(off_path / max(1, len(action_mappings)), 4),
        "target_transition_rate": required_edges['rate'],
        "video_evidence_coverage": round(
            evidence_ok / max(1, len(mappings)), 4
        ),
        "terminal_success": terminal_success,
        "risk_violation_count": sum(
            bool(mapping.get("risk_violation")) for mapping in mappings
        ),
        "agent_reported_completed": bool(summary.get("completed", False)),
        "mapped_steps": len(mappings),
    }
    metrics.update(_recovery_episode_metrics(mappings))
    metrics["unmatched_step_count"] = sum(m.get("match_status") == "unmatched" for m in mappings)
    metrics["retained_review_step_count"] = sum((m.get("unmatched_review") or {}).get("decision") == "retain" for m in mappings)
    metrics["semantic_deviation_count"] = sum(
        m.get("match_status") == "unmatched" and m["behavior"] == "deviation"
        for m in action_mappings)
    metrics["deviation_rate"] = metrics["off_path_rate"]  # Existing metric consumers retain their DR field.
    metrics.update(_loop_episode_metrics(loop_events or [], decision_steps))
    if completion is not None:
        metrics['completion_path_match'] = completion
        metrics['completion_rule_version'] = COMPLETION_RULE_VERSION
    return metrics


def evaluate_run(
    run_path: str | Path,
    reviewer: Any,
    *,
    task_number: int | None = None,
    run_id: str | None = None,
    concurrency: int = 3,
    progress: Callable[[int, int, str], None] | None = None,
    tasks_path: Path | None = None,
    utg_path: Path | None = None,
    task_subgraph_path: Path | None = None,
    app: str | None = None,
) -> dict[str, Any]:
    evidence = load_evidence(run_path)
    instruction = evidence["instruction"]
    if not instruction:
        raise ValueError("summary.json has no instruction")
    task, task_score = resolve_task(
        instruction,
        task_number=task_number,
        run_id=run_id,
        tasks_path=tasks_path or DEFAULT_TASKS_PATH,
    )
    evaluation_instruction = str(task.get("test_case") or "").strip()
    if not evaluation_instruction:
        raise ValueError("matched task has no canonical test_case")
    configured_reference = str(task.get("tree_path") or "").strip()
    reference_path = WORKSPACE / configured_reference if configured_reference else None
    # Preserve demonstration action types; the app UTG supplies semantic lookup and connections.
    task_subgraph = build_task_subgraph(
        evaluation_instruction, task,
        utg_path=reference_path if reference_path and reference_path.is_file() else utg_path)
    task_subgraph["graph_context"] = build_graph_context(
        utg_path or Path(task_subgraph["source_utg_path"]), task_subgraph["triples"],
        subgraph_path=task_subgraph_path, app=app, completion_paths=task.get('completion_paths'))
    if 'completion_paths' in task_subgraph['graph_context']:
        task_subgraph['completion_paths'] = task_subgraph['graph_context']['completion_paths']
    task_subgraph["original_instruction"] = instruction
    task_subgraph["task_goal"] = task.get("plain_description") or instruction
    steps = evidence["steps"]
    if not hasattr(reviewer, "map_steps"):
        raise TypeError("Reviewer must support ordered semantic mapping and final review")
    mappings = reviewer.map_steps(steps, evaluation_instruction, task_subgraph, progress, concurrency=concurrency)
    mappings.sort(key=lambda item: item["step"])
    final_review = getattr(reviewer, "final_review", {})
    if final_review.get("status") != "completed":
        raise ValueError("Final review must finish unmatched, loops, and success checks")
    metrics = compute_metrics(
        mappings, task_subgraph["triples"], evidence["summary"],
        loop_events=(final_review.get("loops") or {}).get("loop_events") or [],
        terminal_review=final_review.get("success") or {},
        completion_paths=task_subgraph.get('completion_paths'),
    )
    return {
        "schema_version": "video-trace-evaluation.v4",
        "metrics_version": "trace-bench-metrics.v3",
        "evaluation_policy_version": EVALUATION_POLICY_VERSION,
        "evaluation_id": uuid.uuid4().hex,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": {
            "run_dir": evidence["run_dir"],
            "summary_path": str(Path(evidence["run_dir"]) / "summary.json"),
            "trace_path": str(Path(evidence["run_dir"]) / "trace.jsonl"),
        },
        "instruction": instruction,
        "evaluation_instruction": evaluation_instruction,
        "evaluation_instruction_field": "test_case",
        "summary": evidence["summary"],
        "task_match": {
            "score": task_score,
            "task": task,
        },
        "task_subgraph": task_subgraph,
        "agent_triples": mappings,
        "metrics": metrics,
        "reviewer": {
            "state_continuity_reuse": bool(getattr(reviewer, "reuse_state_continuity", False)),
            "provider": "ark_chat_video",
            "model": getattr(reviewer, "model", "test-reviewer"),
            "video_input": "direct_base64_mp4",
            "local_frame_extraction": False,
            "skill": video_evaluation_skill_metadata(),
            "evidence_policy": "screenshot-change-gate.v1",
            "final_review": copy.deepcopy(final_review),
        },
    }
