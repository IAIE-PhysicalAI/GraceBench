from __future__ import annotations

import base64
import copy
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class ModelAgentError(RuntimeError):
    pass


class ArkDoubaoAgent:
    """OpenAI-compatible visual agent for Volcengine Ark / Doubao endpoints."""

    def __init__(
        self,
        *,
        api_key: str,
        api_base: str,
        model: str,
        protocol: str = "responses",
        timeout_seconds: float = 120.0,
        max_output_tokens: int = 1024,
        temperature: float = 0.0,
        max_format_retries: int = 5,
        max_transport_retries: int = 5,
        transport_retry_backoff_seconds: float = 2.0,
    ):
        if not api_key:
            raise ValueError("api_key is required")
        if not api_base:
            raise ValueError("api_base is required")
        if not model:
            raise ValueError("model is required")
        if protocol not in {"responses", "chat_completions"}:
            raise ValueError("protocol must be responses or chat_completions")
        if max_format_retries < 0:
            raise ValueError("max_format_retries must be non-negative")
        if max_transport_retries < 0:
            raise ValueError("max_transport_retries must be non-negative")
        if transport_retry_backoff_seconds < 0:
            raise ValueError("transport_retry_backoff_seconds must be non-negative")
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.protocol = protocol
        self.timeout_seconds = timeout_seconds
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.max_format_retries = max_format_retries
        self.max_transport_retries = max_transport_retries
        self.transport_retry_backoff_seconds = transport_retry_backoff_seconds
        self.last_response: dict[str, Any] | None = None
        self.last_responses: list[dict[str, Any]] = []
        self.last_format_errors: list[str] = []

    @classmethod
    def from_env(cls) -> "ArkDoubaoAgent":
        api_key = _first_env(
            "PROBENCH_ARK_API_KEY",
            "ARK_API_KEY",
            "EXPLORATION_AGENT_API_KEY",
            "EXPLORER_VISUAL_ANALYSIS_API_KEY",
        )
        api_base = _first_env(
            "PROBENCH_ARK_API_BASE",
            "ARK_API_BASE",
            "EXPLORATION_AGENT_API_BASE",
            "EXPLORER_VISUAL_ANALYSIS_API_BASE",
        )
        model = _first_env(
            "PROBENCH_ARK_MODEL",
            "ARK_MODEL",
            "EXPLORATION_AGENT_MODEL",
            "EXPLORER_VISUAL_ANALYSIS_MODEL",
        )
        if not api_key:
            raise ModelAgentError("Missing Ark API key environment variable.")
        if not api_base:
            raise ModelAgentError("Missing Ark API base environment variable.")
        if not model:
            raise ModelAgentError("Missing Ark model environment variable.")
        return cls(
            api_key=api_key,
            api_base=api_base,
            model=model,
            protocol=os.environ.get("PROBENCH_ARK_PROTOCOL")
            or os.environ.get("EXPLORATION_AGENT_API_PROTOCOL", "responses"),
            timeout_seconds=float(
                os.environ.get("PROBENCH_ARK_TIMEOUT_SECONDS")
                or os.environ.get("EXPLORATION_AGENT_TIMEOUT_SECONDS", "120")
            ),
            max_output_tokens=int(
                os.environ.get("PROBENCH_ARK_MAX_OUTPUT_TOKENS")
                or os.environ.get("EXPLORATION_AGENT_MAX_OUTPUT_TOKENS", "1024")
            ),
            max_format_retries=int(
                os.environ.get("PROBENCH_ARK_MAX_FORMAT_RETRIES", "5")
            ),
            max_transport_retries=int(
                os.environ.get("PROBENCH_ARK_MAX_TRANSPORT_RETRIES", "5")
            ),
            transport_retry_backoff_seconds=float(
                os.environ.get(
                    "PROBENCH_ARK_TRANSPORT_RETRY_BACKOFF_SECONDS",
                    "2",
                )
            ),
        )

    @property
    def endpoint(self) -> str:
        if self.protocol == "responses":
            return self.api_base if self.api_base.endswith("/responses") else self.api_base + "/responses"
        return (
            self.api_base
            if self.api_base.endswith("/chat/completions")
            else self.api_base + "/chat/completions"
        )

    def predict(self, observation: Any) -> dict[str, Any]:
        self.last_response = None
        self.last_responses = []
        self.last_format_errors = []
        system_prompt = _system_prompt()
        user_prompt = _user_prompt(
            observation,
            use_action_tools=self.protocol == "chat_completions",
        )
        screenshot_path = Path(observation.screenshot_path)
        payload = self._payload(system_prompt, user_prompt, screenshot_path)
        last_error = ""
        for attempt in range(self.max_format_retries + 1):
            request_payload = (
                payload
                if attempt == 0
                else self._format_retry_payload(payload, attempt, last_error)
            )
            response_payload = self._post(request_payload)
            self.last_response = response_payload
            self.last_responses.append(response_payload)
            try:
                return _extract_json(response_payload, protocol=self.protocol)
            except ModelAgentError as exc:
                last_error = str(exc)
                self.last_format_errors.append(last_error)
                if self.protocol != "chat_completions" or attempt >= self.max_format_retries:
                    raise ModelAgentError(
                        f"{last_error} Format validation failed after "
                        f"{attempt + 1} model response(s)."
                    ) from exc
        raise AssertionError("unreachable")

    def _format_retry_payload(
        self,
        payload: dict[str, Any],
        retry_number: int,
        previous_error: str,
    ) -> dict[str, Any]:
        retry_payload = copy.deepcopy(payload)
        correction = (
            " OUTPUT FORMAT CORRECTION "
            f"{retry_number}/{self.max_format_retries}: the previous response was rejected "
            f"because {previous_error} Re-evaluate the same task and screenshot. "
            "Call exactly one of the provided action tools and emit no prose or JSON text."
        )
        retry_payload["messages"][0]["content"] += correction
        return retry_payload

    def _payload(self, system_prompt: str, user_prompt: str, screenshot_path: Path) -> dict[str, Any]:
        if self.protocol == "responses":
            payload = {
                "model": self.model,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_image", "image_url": _data_url(screenshot_path)},
                            {"type": "input_text", "text": system_prompt + "\n\n" + user_prompt},
                        ],
                    }
                ],
                "max_output_tokens": self.max_output_tokens,
            }
            model_name = self.model.lower()
            omit_reasoning = (
                model_name == "gpt-chat-latest"
                or model_name.startswith("gpt-5.5")
                or model_name.startswith("gpt-5.6-")
            )
            if not omit_reasoning:
                payload["reasoning"] = {"effort": "minimal"}
            return payload

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": _data_url(screenshot_path)}},
                    ],
                },
            ],
            "tools": _action_tools(),
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        model_name = self.model.lower()
        if any(name in model_name for name in ("qwen", "deepseek")):
            payload["enable_thinking"] = False
        elif "glm" in model_name:
            payload["reasoning_effort"] = "low"
        return payload

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        retryable_http_statuses = {408, 429, 500, 502, 503, 504}
        for attempt in range(self.max_transport_retries + 1):
            request = urllib.request.Request(
                self.endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                method="POST",
                headers={
                    "Authorization": "Bearer " + self.api_key,
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(
                    request,
                    timeout=self.timeout_seconds,
                ) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace").strip()
                if (
                    exc.code not in retryable_http_statuses
                    or attempt >= self.max_transport_retries
                ):
                    raise ModelAgentError(
                        f"Model API returned HTTP {exc.code} after "
                        f"{attempt + 1} request(s): {body[:2000]}"
                    ) from exc
            except (OSError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt >= self.max_transport_retries:
                    raise ModelAgentError(
                        f"Model API request failed after {attempt + 1} "
                        f"request(s): {exc}"
                    ) from exc
            delay = min(
                self.transport_retry_backoff_seconds * (2**attempt),
                30.0,
            )
            if delay:
                time.sleep(delay)
        raise AssertionError("unreachable")


def load_env_file(path: str | Path) -> None:
    env_path = Path(path)
    if not env_path.exists():
        raise FileNotFoundError(env_path)
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _first_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _system_prompt() -> str:
    return (
        "You are a GUI agent controlling one Android app through primitive actions. "
        "Choose exactly one action. When action tools are available, call exactly one tool and "
        "emit no text. Tool arguments must contain only the parameters declared by that tool; "
        "never include an action field in tool arguments. Otherwise return exactly one valid JSON "
        "object and no markdown. "
        "Allowed actions are CLICK, SWIPE, TYPE, ENTER, BACK, WAIT, COMPLETE. "
        "Do not use HOME. CLICK and SWIPE must use integer pixel coordinates from the provided "
        "screen_size and must include coordinate_space='pixel'. Never normalize coordinates to "
        "0-1 or 0-1000. The center values in ui_elements are already pixel coordinates and must "
        "be copied directly without scaling. "
        "The screenshot is the source of truth. ui_elements are only auxiliary and may lag behind the screenshot; "
        "if they conflict, follow the screenshot. "
        "If a task says to select, choose, open, or enter a visible target, the next action should click "
        "that target unless it is already clearly selected or the app shows a blocking error. "
        "Seeing the target on screen is not enough to mark the task complete. "
        "For example, if the task is to choose a gift and the gift card is visible in a gift panel, "
        "return CLICK at the center of that gift card, not COMPLETE. "
        "When ui_elements are provided and one matches the target, prefer the element center coordinates "
        "from ui_elements over visual guessing. "
        "If history shows you already clicked the requested target and the app now shows an error, "
        "an empty loading/error panel, or no further safe action, return COMPLETE with that reason. "
        "After clicking the requested target, do not WAIT more than once on a blank or unchanged panel; "
        "return COMPLETE if the next screenshot still has no safe progress. "
        "Opening a gift panel and selecting a gift card are allowed. "
        "Never click buttons for sending gifts, charging, payment, purchase, transfer, or confirmation. "
        "If the target action would require sending money or confirming payment, return COMPLETE with a reason."
    )


def _user_prompt(observation: Any, *, use_action_tools: bool = False) -> str:
    history = getattr(observation, "history", [])
    screen_width = int(getattr(observation, "width", 0) or 0)
    screen_height = int(getattr(observation, "height", 0) or 0)
    compact_history = []
    for item in history[-8:]:
        compact_history.append(
            {
                "step": item.get("step"),
                "status": item.get("status"),
                "action": item.get("parsed_action"),
                "error": item.get("error"),
            }
        )
    payload = {
        "task_instruction": getattr(observation, "instruction", ""),
        "current_step": getattr(observation, "step", 0),
        "screen_size": {
            "width": screen_width,
            "height": screen_height,
        },
        "coordinate_contract": {
            "coordinate_space": "pixel",
            "x_range": [
                0,
                max(0, screen_width - 1),
            ],
            "y_range": [
                0,
                max(0, screen_height - 1),
            ],
            "ui_element_centers_are_pixels": True,
        },
        "foreground_package": getattr(observation, "foreground_package", None),
        "ui_elements": getattr(observation, "ui_elements", []),
        "history": compact_history,
    }
    if use_action_tools:
        payload["tool_contract"] = {
            "call_exactly_one_action_tool": True,
            "arguments_only": True,
            "do_not_include_action_field": True,
        }
    else:
        payload["output_schema"] = {
            "click": {
                "action": "CLICK",
                "coordinate_space": "pixel",
                "x": screen_width // 2,
                "y": screen_height // 2,
            },
            "swipe": {
                "action": "SWIPE",
                "coordinate_space": "pixel",
                "start_x": screen_width // 2,
                "start_y": round(screen_height * 0.8),
                "end_x": screen_width // 2,
                "end_y": round(screen_height * 0.2),
                "duration_ms": 500,
            },
            "type": {"action": "TYPE", "text": "text to input"},
            "wait": {"action": "WAIT", "seconds": 2},
            "back": {"action": "BACK"},
            "enter": {"action": "ENTER"},
            "complete": {"action": "COMPLETE", "reason": "short reason"},
        }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _action_tools() -> list[dict[str, Any]]:
    integer = {"type": "integer"}
    string = {"type": "string"}
    pixel = {"type": "string", "enum": ["pixel"]}
    return [
        _action_tool(
            "gui_click",
            "Click one point using integer pixel coordinates.",
            {"coordinate_space": pixel, "x": integer, "y": integer},
        ),
        _action_tool(
            "gui_swipe",
            "Swipe between two points using integer pixel coordinates.",
            {
                "coordinate_space": pixel,
                "start_x": integer,
                "start_y": integer,
                "end_x": integer,
                "end_y": integer,
                "duration_ms": integer,
            },
        ),
        _action_tool(
            "gui_type",
            "Type text into the currently focused input.",
            {"text": string},
        ),
        _action_tool("gui_enter", "Press the Enter key.", {}),
        _action_tool("gui_back", "Press the Android Back button.", {}),
        _action_tool(
            "gui_wait",
            "Wait briefly for the current screen to update.",
            {"seconds": {"type": "number"}},
        ),
        _action_tool(
            "gui_complete",
            "Stop because the task is complete or no safe progress remains.",
            {"reason": string},
        ),
    ]


def _action_tool(
    name: str,
    description: str,
    properties: dict[str, Any],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
            "strict": True,
        },
    }


def _extract_json(payload: dict[str, Any], *, protocol: str) -> dict[str, Any]:
    if protocol == "responses":
        texts: list[str] = []
        for item in payload.get("output", []):
            if not isinstance(item, dict):
                continue
            for content in item.get("content", []):
                if not isinstance(content, dict):
                    continue
                text = content.get("text")
                if content.get("type") in {"output_text", "text"} and isinstance(text, str):
                    texts.append(text)
        if not texts and isinstance(payload.get("output_text"), str):
            texts.append(payload["output_text"])
        if not texts:
            raise ModelAgentError("Responses API returned no output text.")
        return _loads_json_object("".join(texts))

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ModelAgentError("Chat completions API returned no choices.")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ModelAgentError("Chat completions API returned no message.")
    return _action_from_tool_calls(message.get("tool_calls"))


def _action_from_tool_calls(tool_calls: Any) -> dict[str, Any]:
    if not isinstance(tool_calls, list) or len(tool_calls) != 1:
        count = len(tool_calls) if isinstance(tool_calls, list) else 0
        raise ModelAgentError(f"Model must return exactly one action tool call; got {count}.")
    tool_call = tool_calls[0]
    if not isinstance(tool_call, dict) or tool_call.get("type") != "function":
        raise ModelAgentError("Model returned an invalid action tool call.")
    function = tool_call.get("function")
    if not isinstance(function, dict):
        raise ModelAgentError("Model action tool call has no function.")
    name = function.get("name")
    arguments = function.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, str):
        raise ModelAgentError("Model action tool call has invalid name or arguments.")
    try:
        values = json.loads(arguments)
    except json.JSONDecodeError as exc:
        raise ModelAgentError("Model action tool arguments are not valid JSON.") from exc
    if not isinstance(values, dict):
        raise ModelAgentError("Model action tool arguments must be one JSON object.")

    if name == "gui_click":
        _require_tool_arguments(
            values,
            {"coordinate_space": "string", "x": "integer", "y": "integer"},
        )
        _require_pixel_coordinate_space(values)
        return {
            "action": "CLICK",
            **values,
        }
    if name == "gui_swipe":
        _require_tool_arguments(
            values,
            {
                "coordinate_space": "string",
                "start_x": "integer",
                "start_y": "integer",
                "end_x": "integer",
                "end_y": "integer",
                "duration_ms": "integer",
            },
        )
        _require_pixel_coordinate_space(values)
        return {
            "action": "SWIPE",
            **values,
        }
    if name == "gui_type":
        _require_tool_arguments(values, {"text": "string"})
        return {"action": "TYPE", **values}
    if name == "gui_enter":
        _require_tool_arguments(values, {})
        return {"action": "ENTER"}
    if name == "gui_back":
        _require_tool_arguments(values, {})
        return {"action": "BACK"}
    if name == "gui_wait":
        _require_tool_arguments(values, {"seconds": "number"})
        return {"action": "WAIT", **values}
    if name == "gui_complete":
        _require_tool_arguments(values, {"reason": "string"})
        return {"action": "COMPLETE", **values}
    raise ModelAgentError(f"Model returned unknown action tool: {name!r}.")


def _require_tool_arguments(values: dict[str, Any], expected: dict[str, str]) -> None:
    if set(values) != set(expected):
        raise ModelAgentError(
            "Model action tool arguments have unexpected fields: "
            f"expected {sorted(expected)}, got {sorted(values)}."
        )
    for key, expected_type in expected.items():
        value = values[key]
        valid = (
            expected_type == "integer"
            and type(value) is int
            or expected_type == "number"
            and type(value) in {int, float}
            or expected_type == "string"
            and isinstance(value, str)
        )
        if not valid:
            raise ModelAgentError(
                f"Model action tool argument {key!r} must be {expected_type}; "
                f"got {type(value).__name__}."
            )


def _require_pixel_coordinate_space(values: dict[str, Any]) -> None:
    if values["coordinate_space"] != "pixel":
        raise ModelAgentError(
            "Model action tool coordinate_space must be 'pixel'; "
            f"got {values['coordinate_space']!r}."
        )


def _loads_json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    candidates = [cleaned]
    extracted = _first_json_object(cleaned)
    if extracted and extracted != cleaned:
        candidates.append(extracted)
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ModelAgentError("Model did not return a valid JSON object: " + cleaned[:500])


def _first_json_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    quoted = False
    escaped = False
    for index in range(start, len(text)):
        character = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
            continue
        if character == '"':
            quoted = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None
