from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from probench_env.model_agent import (
    ArkDoubaoAgent,
    ModelAgentError,
    _extract_json,
    _loads_json_object,
    _system_prompt,
    _user_prompt,
)


class ModelAgentCoordinateTest(unittest.TestCase):
    def test_retries_retryable_http_error(self) -> None:
        agent = ArkDoubaoAgent(
            api_key="test",
            api_base="https://example.com/v1",
            model="test-model",
            max_transport_retries=2,
            transport_retry_backoff_seconds=0,
        )
        error = urllib.error.HTTPError(
            agent.endpoint,
            500,
            "Internal Server Error",
            {},
            io.BytesIO(b'{"error":"temporary"}'),
        )
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b'{"status":"ok"}'

        with patch(
            "probench_env.model_agent.urllib.request.urlopen",
            side_effect=[error, response],
        ) as urlopen:
            result = agent._post({"input": []})

        self.assertEqual(result, {"status": "ok"})
        self.assertEqual(urlopen.call_count, 2)

    def test_does_not_retry_nonretryable_http_error(self) -> None:
        agent = ArkDoubaoAgent(
            api_key="test",
            api_base="https://example.com/v1",
            model="test-model",
            max_transport_retries=2,
            transport_retry_backoff_seconds=0,
        )
        error = urllib.error.HTTPError(
            agent.endpoint,
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"error":"unauthorized"}'),
        )

        with patch(
            "probench_env.model_agent.urllib.request.urlopen",
            side_effect=error,
        ) as urlopen:
            with self.assertRaisesRegex(ModelAgentError, "HTTP 401"):
                agent._post({"input": []})

        self.assertEqual(urlopen.call_count, 1)

    def test_responses_payload_omits_reasoning_for_incompatible_gpt_models(
        self,
    ) -> None:
        for model in ("gpt-5.6-sol", "gpt-chat-latest", "gpt-5.5"):
            with self.subTest(model=model):
                agent = ArkDoubaoAgent(
                    api_key="test",
                    api_base="https://example.com/v1",
                    model=model,
                    protocol="responses",
                )
                with tempfile.TemporaryDirectory() as directory:
                    screenshot = Path(directory) / "screen.png"
                    screenshot.write_bytes(b"image")
                    payload = agent._payload("system", "user", screenshot)

                self.assertNotIn("reasoning", payload)
                self.assertEqual(payload["model"], model)
                self.assertEqual(payload["max_output_tokens"], 1024)

    def test_responses_payload_keeps_reasoning_for_existing_models(self) -> None:
        agent = ArkDoubaoAgent(
            api_key="test",
            api_base="https://example.com/v1",
            model="existing-model",
            protocol="responses",
        )
        with tempfile.TemporaryDirectory() as directory:
            screenshot = Path(directory) / "screen.png"
            screenshot.write_bytes(b"image")
            payload = agent._payload("system", "user", screenshot)

        self.assertEqual(payload["reasoning"], {"effort": "minimal"})

    def test_chat_payload_disables_thinking_for_gui_actions(self) -> None:
        agent = ArkDoubaoAgent(
            api_key="test",
            api_base="https://example.com/v1",
            model="qwen3.8-27b",
            protocol="chat_completions",
        )
        with tempfile.TemporaryDirectory() as directory:
            screenshot = Path(directory) / "screen.png"
            screenshot.write_bytes(b"image")
            payload = agent._payload("system", "user", screenshot)

        self.assertFalse(payload["enable_thinking"])
        self.assertEqual(payload["tool_choice"], "required")
        self.assertFalse(payload["parallel_tool_calls"])
        self.assertNotIn("response_format", payload)
        tools = {tool["function"]["name"]: tool["function"] for tool in payload["tools"]}
        self.assertEqual(
            set(tools),
            {
                "gui_click",
                "gui_swipe",
                "gui_type",
                "gui_enter",
                "gui_back",
                "gui_wait",
                "gui_complete",
            },
        )
        click = tools["gui_click"]
        self.assertTrue(click["strict"])
        self.assertEqual(
            click["parameters"]["required"],
            ["coordinate_space", "x", "y"],
        )
        self.assertEqual(
            click["parameters"]["properties"]["coordinate_space"],
            {"type": "string", "enum": ["pixel"]},
        )
        self.assertEqual(click["parameters"]["properties"]["x"], {"type": "integer"})
        self.assertEqual(click["parameters"]["properties"]["y"], {"type": "integer"})
        self.assertFalse(click["parameters"]["additionalProperties"])

    def test_chat_payload_omits_qwen_thinking_flag_for_gemini(self) -> None:
        agent = ArkDoubaoAgent(
            api_key="test",
            api_base="https://example.com/v1",
            model="gemini-3.5-flash",
            protocol="chat_completions",
        )
        with tempfile.TemporaryDirectory() as directory:
            screenshot = Path(directory) / "screen.png"
            screenshot.write_bytes(b"image")
            payload = agent._payload("system", "user", screenshot)

        self.assertNotIn("enable_thinking", payload)
        self.assertEqual(payload["tool_choice"], "required")
        self.assertFalse(payload["parallel_tool_calls"])

    def test_chat_payload_disables_thinking_for_deepseek(self) -> None:
        agent = ArkDoubaoAgent(
            api_key="test",
            api_base="https://example.com/v1",
            model="deepseek-v4.1-flash",
            protocol="chat_completions",
        )
        with tempfile.TemporaryDirectory() as directory:
            screenshot = Path(directory) / "screen.png"
            screenshot.write_bytes(b"image")
            payload = agent._payload("system", "user", screenshot)

        self.assertFalse(payload["enable_thinking"])
        self.assertEqual(payload["tool_choice"], "required")
        self.assertFalse(payload["parallel_tool_calls"])

    def test_chat_payload_uses_lowest_reasoning_effort_for_glm(self) -> None:
        agent = ArkDoubaoAgent(
            api_key="test",
            api_base="https://example.com/v1",
            model="ZHIPU/GLM-5.3-Flash",
            protocol="chat_completions",
        )
        with tempfile.TemporaryDirectory() as directory:
            screenshot = Path(directory) / "screen.png"
            screenshot.write_bytes(b"image")
            payload = agent._payload("system", "user", screenshot)

        self.assertNotIn("enable_thinking", payload)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertEqual(payload["tool_choice"], "required")
        self.assertFalse(payload["parallel_tool_calls"])

    def test_extracts_one_typed_action_tool_call(self) -> None:
        action = _extract_json(
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "gui_click",
                                        "arguments": (
                                            '{"coordinate_space":"pixel",'
                                            '"x":390,"y":111}'
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            protocol="chat_completions",
        )

        self.assertEqual(
            action,
            {
                "action": "CLICK",
                "coordinate_space": "pixel",
                "x": 390,
                "y": 111,
            },
        )

    def test_retries_format_only_and_keeps_all_model_responses(self) -> None:
        agent = ArkDoubaoAgent(
            api_key="test",
            api_base="https://example.com/v1",
            model="qwen3.8-max",
            protocol="chat_completions",
            max_format_retries=2,
        )
        responses = [
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"action":"BACK"}',
                            "tool_calls": [],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "gui_back",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        ]
        requests = []

        def fake_post(payload):
            requests.append(payload)
            return responses.pop(0)

        agent._post = fake_post
        with tempfile.TemporaryDirectory() as directory:
            screenshot = Path(directory) / "screen.png"
            screenshot.write_bytes(b"image")
            action = agent.predict(
                SimpleNamespace(
                    instruction="go back",
                    step=0,
                    width=720,
                    height=1600,
                    screenshot_path=str(screenshot),
                    foreground_package="com.example",
                    ui_elements=[],
                    history=[],
                )
            )

        self.assertEqual(action, {"action": "BACK"})
        self.assertEqual(len(requests), 2)
        self.assertEqual(len(agent.last_responses), 2)
        self.assertEqual(len(agent.last_format_errors), 1)
        self.assertEqual(agent.last_response, agent.last_responses[-1])
        self.assertIn(
            "OUTPUT FORMAT CORRECTION",
            requests[1]["messages"][0]["content"],
        )

    def test_format_retry_exhaustion_fails_closed(self) -> None:
        agent = ArkDoubaoAgent(
            api_key="test",
            api_base="https://example.com/v1",
            model="qwen3.8-max",
            protocol="chat_completions",
            max_format_retries=1,
        )
        response = {
            "choices": [
                {
                    "message": {
                        "content": '{"action":"BACK"}',
                        "tool_calls": [],
                    }
                }
            ]
        }
        agent._post = Mock(return_value=response)

        with tempfile.TemporaryDirectory() as directory:
            screenshot = Path(directory) / "screen.png"
            screenshot.write_bytes(b"image")
            with self.assertRaisesRegex(
                ModelAgentError,
                "failed after 2 model response",
            ):
                agent.predict(
                    SimpleNamespace(
                        instruction="go back",
                        step=0,
                        width=720,
                        height=1600,
                        screenshot_path=str(screenshot),
                        foreground_package="com.example",
                        ui_elements=[],
                        history=[],
                    )
                )

        self.assertEqual(len(agent.last_responses), 2)
        self.assertEqual(len(agent.last_format_errors), 2)

    def test_rejects_string_coordinates_from_action_tool(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "gui_click",
                                    "arguments": (
                                        '{"coordinate_space":"pixel",'
                                        '"x":"390","y":"111"}'
                                    ),
                                },
                            }
                        ]
                    }
                }
            ]
        }

        with self.assertRaisesRegex(ModelAgentError, "'x' must be integer"):
            _extract_json(payload, protocol="chat_completions")

    def test_rejects_multiple_action_tool_calls(self) -> None:
        call = {
            "type": "function",
            "function": {
                "name": "gui_back",
                "arguments": "{}",
            },
        }
        payload = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [call, call],
                    }
                }
            ]
        }

        with self.assertRaisesRegex(ModelAgentError, "exactly one action tool call"):
            _extract_json(payload, protocol="chat_completions")

    def test_prompt_requires_dynamic_pixel_coordinates(self) -> None:
        observation = SimpleNamespace(
            instruction="test",
            step=0,
            width=720,
            height=1600,
            foreground_package="com.example",
            ui_elements=[],
            history=[],
        )

        payload = json.loads(_user_prompt(observation))

        self.assertIn("coordinate_space='pixel'", _system_prompt())
        self.assertIn("Never normalize coordinates", _system_prompt())
        self.assertEqual(
            payload["coordinate_contract"],
            {
                "coordinate_space": "pixel",
                "x_range": [0, 719],
                "y_range": [0, 1599],
                "ui_element_centers_are_pixels": True,
            },
        )
        self.assertEqual(
            payload["output_schema"]["click"],
            {
                "action": "CLICK",
                "coordinate_space": "pixel",
                "x": 360,
                "y": 800,
            },
        )

    def test_tool_prompt_does_not_include_json_action_examples(self) -> None:
        observation = SimpleNamespace(
            instruction="test",
            step=0,
            width=720,
            height=1600,
            foreground_package="com.example",
            ui_elements=[],
            history=[],
        )

        payload = json.loads(_user_prompt(observation, use_action_tools=True))

        self.assertNotIn("output_schema", payload)
        self.assertEqual(
            payload["tool_contract"],
            {
                "call_exactly_one_action_tool": True,
                "arguments_only": True,
                "do_not_include_action_field": True,
            },
        )
        self.assertIn("never include an action field", _system_prompt())

    def test_rejects_orphan_coordinate_when_y_is_missing(self) -> None:
        with self.assertRaises(ModelAgentError):
            _loads_json_object(
                '{"action":"CLICK","coordinate_space":"pixel",'
                '"x":255,"178"}'
            )

    def test_rejects_orphan_coordinate_before_explicit_y(self) -> None:
        with self.assertRaises(ModelAgentError):
            _loads_json_object(
                '{"action":"CLICK","coordinate_space":"pixel",'
                '"x":323,"114","y":114}'
            )

    def test_rejects_coordinate_before_reason(self) -> None:
        with self.assertRaises(ModelAgentError):
            _loads_json_object(
                '{"action":"CLICK","coordinate_space":"pixel",'
                '"x":992,"1323","reason":"open options"}'
            )

    def test_rejects_bare_coordinate_before_explicit_y(self) -> None:
        with self.assertRaises(ModelAgentError):
            _loads_json_object(
                '{"action":"CLICK","coordinate_space":"pixel",'
                '"x":138,260,"y":260}'
            )

    def test_preserves_reversed_y_pair_without_repair(self) -> None:
        value = _loads_json_object(
                '{"action":"CLICK","coordinate_space":"pixel",'
                '"x":450,"574":"y"}'
            )
        self.assertNotIn("y", value)

    def test_rejects_click_from_misplaced_coordinate_quotes(self) -> None:
        cases = [
            '{"action":"CLICK","coordinate_space":"pixel",'
            '"x":786,"y":2217","reason":"next"}',
            '{"action":"CLICK","coordinate_space":"pixel",'
            '"x":260,358}',
            '{"action":"CLICK","coordinate_space":"pixel",'
            '"x":"135","250"}',
            '{"action":"CLICK","coordinate_space":"pixel",'
            '"x":138,"260":y,"y":260}',
        ]

        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ModelAgentError):
                    _loads_json_object(text)


if __name__ == "__main__":
    unittest.main()
