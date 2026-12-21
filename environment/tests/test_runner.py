from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

from probench_env.action import Action
from probench_env.agent import ReplayAgent
from probench_env.device import DeviceExecutionError
from probench_env.fake_device import FakeDeviceController
from probench_env.model_agent import ModelAgentError
from probench_env.runner import ProBenchRunner, RunConfig, timestamped_run_dir


class EventDevice(FakeDeviceController):
    def __init__(self, events: list[str]):
        super().__init__(package="com.example")
        self.events = events

    def screenshot(self, path: str | Path) -> Path:
        self.events.append("screenshot")
        return super().screenshot(path)

    def execute(
        self,
        action: Action,
        width: int | None = None,
        height: int | None = None,
    ) -> dict[str, Any]:
        self.events.append("execute")
        return super().execute(action, width=width, height=height)


class SafetyEventDevice(EventDevice):
    def ui_hierarchy(self) -> str:
        self.events.append("ui_hierarchy")
        return super().ui_hierarchy()


class InputMethodLifecycleDevice(FakeDeviceController):
    def __init__(self, events: list[str], *, fail_startup: bool = False):
        super().__init__(package="com.example")
        self.events = events
        self.fail_startup = fail_startup

    def prepare_input_method(self) -> None:
        self.events.append("ime_prepare")

    def restore_input_method(self) -> None:
        self.events.append("ime_restore")

    def force_stop(self, package: str) -> str:
        if self.fail_startup:
            raise DeviceExecutionError("startup failed")
        return super().force_stop(package)


class FailingModelAgent:
    last_response = {"choices": [{"message": {"content": '{"action":"CLICK","x":1,2}'}}]}

    def predict(self, observation: Any) -> dict[str, Any]:
        del observation
        raise ModelAgentError("invalid model JSON")


class FakeVideoRecorder:
    def __init__(self, events: list[str], fail_start: bool = False):
        self.events = events
        self.fail_start = fail_start
        self.output_path: Path | None = None

    def start_step(self, step: int, output_path: str | Path) -> None:
        self.events.append(f"video_start:{step}")
        if self.fail_start:
            raise RuntimeError("recorder unavailable")
        self.output_path = Path(output_path)

    def stop_step(self) -> dict[str, Any]:
        self.events.append("video_stop")
        assert self.output_path is not None
        self.output_path.write_bytes(b"fake-mp4")
        return {
            "path": str(self.output_path),
            "duration_seconds": 1.25,
            "size_bytes": self.output_path.stat().st_size,
        }


class FakeRunVideoRecorder:
    def __init__(self, events: list[str]):
        self.events = events
        self.source_path: Path | None = None
        self.markers: dict[int, Path] = {}
        self.active = False

    def start_run(self, output_path: str | Path) -> None:
        self.events.append("run_video_start")
        self.source_path = Path(output_path)
        self.active = True

    def mark_action(self, step: int, output_path: str | Path) -> dict[str, Any]:
        self.events.append(f"action_mark:{step}")
        target = Path(output_path)
        self.markers[step] = target
        return {
            "status": "pending",
            "path": str(target),
            "action_offset_seconds": 1.0,
        }

    def finish_action(self, step: int) -> dict[str, Any]:
        self.events.append(f"action_finish:{step}")
        return {
            "status": "pending",
            "path": str(self.markers[step]),
            "action_offset_seconds": 1.0,
            "action_end_offset_seconds": 1.5,
            "action_duration_seconds": 0.5,
        }

    def finish_evidence(self, step: int) -> dict[str, Any]:
        self.events.append(f"evidence_finish:{step}")
        return {
            "status": "pending",
            "path": str(self.markers[step]),
            "action_offset_seconds": 1.0,
            "action_end_offset_seconds": 1.5,
            "action_duration_seconds": 0.5,
            "evidence_end_offset_seconds": 2.0,
            "evidence_span_seconds": 1.0,
        }

    def stop_run(self) -> dict[str, Any]:
        self.events.append("run_video_stop")
        assert self.source_path is not None
        self.source_path.write_bytes(b"source-video")
        steps: dict[int, dict[str, Any]] = {}
        for step, path in self.markers.items():
            path.write_bytes(b"step-video")
            steps[step] = {
                "status": "ok",
                "path": str(path),
                "action_offset_seconds": 1.0,
                "action_end_offset_seconds": 1.5,
                "action_duration_seconds": 0.5,
                "evidence_end_offset_seconds": 2.0,
                "evidence_span_seconds": 1.0,
                "duration_seconds": 5.0,
            }
        self.active = False
        return {
            "status": "ok",
            "source": {"path": str(self.source_path), "duration_seconds": 10.0},
            "steps": steps,
        }

    def abort_run(self) -> None:
        if self.active:
            self.events.append("run_video_abort")
            self.active = False


class RunnerTest(unittest.TestCase):
    def test_default_output_directory_uses_only_timestamp(self) -> None:
        out_dir = timestamped_run_dir()
        self.assertEqual(out_dir.parent, Path("work"))
        self.assertRegex(
            out_dir.name,
            re.compile(r"^\d{8}-\d{6}-\d{6}$"),
        )

    def test_runner_writes_trace_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actions = root / "actions.txt"
            actions.write_text("WAIT 0\nCOMPLETE done\n", encoding="utf-8")
            out_dir = root / "run"

            result = ProBenchRunner(
                device=FakeDeviceController(package="com.example"),
                config=RunConfig(
                    instruction="test task",
                    package="com.example",
                    max_steps=5,
                    out_dir=out_dir,
                    post_screenshot_wait_seconds=0,
                ),
            ).run(ReplayAgent(actions))

            self.assertTrue(result.completed)
            self.assertEqual(result.reason, "done")
            self.assertTrue((out_dir / "trace.jsonl").exists())
            self.assertTrue((out_dir / "summary.json").exists())
            self.assertTrue((out_dir / "screenshots" / "step_000.png").exists())
            self.assertTrue((out_dir / "screenshots" / "step_000_post.png").exists())
            self.assertTrue((out_dir / "screenshots" / "step_001_post.png").exists())
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["startup"]["force_stopped"])
            self.assertEqual(summary["startup"]["resolved_state"], "none")

            records = [
                json.loads(line)
                for line in (out_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([record["status"] for record in records], ["ok", "completed"])
            self.assertTrue(
                all(record["screenshots"]["post"]["status"] == "ok" for record in records)
            )

    def test_input_method_is_restored_after_startup_early_return(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            events: list[str] = []
            actions = Path(tmp) / "unused-actions.txt"
            actions.write_text("", encoding="utf-8")
            result = ProBenchRunner(
                device=InputMethodLifecycleDevice(
                    events,
                    fail_startup=True,
                ),
                config=RunConfig(
                    instruction="test IME lifecycle",
                    package="com.example",
                    out_dir=Path(tmp) / "run",
                ),
            ).run(ReplayAgent(actions))

            self.assertFalse(result.completed)
            self.assertEqual(result.reason, "startup_normalization_failed")
            self.assertEqual(events, ["ime_prepare", "ime_restore"])

    def test_trace_history_is_compact_and_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actions = root / "actions.txt"
            actions.write_text("WAIT 0\n" * 10, encoding="utf-8")
            out_dir = root / "run"

            ProBenchRunner(
                device=FakeDeviceController(package="com.example"),
                config=RunConfig(
                    instruction="bounded history",
                    package="com.example",
                    max_steps=10,
                    out_dir=out_dir,
                    post_screenshot_wait_seconds=0,
                ),
            ).run(ReplayAgent(actions))

            records = [
                json.loads(line)
                for line in (out_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(records[0]["observation"]["history"], [])
            self.assertEqual(
                [item["step"] for item in records[-1]["observation"]["history"]],
                list(range(1, 9)),
            )
            self.assertTrue(
                all(
                    set(item) == {"step", "status", "parsed_action", "error"}
                    for record in records
                    for item in record["observation"]["history"]
                )
            )

    def test_step_video_wraps_observation_and_action_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actions = root / "actions.txt"
            actions.write_text("WAIT 0\nCOMPLETE done\n", encoding="utf-8")
            out_dir = root / "run"
            events: list[str] = []

            result = ProBenchRunner(
                device=EventDevice(events),
                config=RunConfig(
                    instruction="test video",
                    package="com.example",
                    max_steps=5,
                    out_dir=out_dir,
                    video_post_step_seconds=0,
                    post_screenshot_wait_seconds=0,
                ),
                video_recorder=FakeVideoRecorder(events),
            ).run(ReplayAgent(actions))

            self.assertTrue(result.completed)
            self.assertEqual(
                events,
                [
                    "video_start:0",
                    "screenshot",
                    "execute",
                    "screenshot",
                    "video_stop",
                    "video_start:1",
                    "screenshot",
                    "execute",
                    "screenshot",
                    "video_stop",
                ],
            )
            records = [
                json.loads(line)
                for line in (out_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([record["video"]["status"] for record in records], ["ok", "ok"])
            self.assertTrue((out_dir / "videos" / "step_000_WAIT.mp4").exists())
            self.assertTrue((out_dir / "videos" / "step_001_COMPLETE.mp4").exists())

    def test_video_start_failure_does_not_abort_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actions = root / "actions.txt"
            actions.write_text("COMPLETE done\n", encoding="utf-8")
            out_dir = root / "run"

            result = ProBenchRunner(
                device=FakeDeviceController(package="com.example"),
                config=RunConfig(
                    instruction="test video failure",
                    package="com.example",
                    out_dir=out_dir,
                    post_screenshot_wait_seconds=0,
                ),
                video_recorder=FakeVideoRecorder([], fail_start=True),
            ).run(ReplayAgent(actions))

            self.assertTrue(result.completed)
            record = json.loads(
                (out_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["video"]["status"], "error")
            self.assertIn("recorder unavailable", record["video"]["error"])

    def test_continuous_video_marks_all_parsed_actions_and_updates_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actions = root / "actions.txt"
            actions.write_text(
                'CLICK(540, 960)\nWAIT 0\nCOMPLETE done\n',
                encoding="utf-8",
            )
            out_dir = root / "run"
            events: list[str] = []

            result = ProBenchRunner(
                device=EventDevice(events),
                config=RunConfig(
                    instruction="continuous video",
                    package="com.example",
                    out_dir=out_dir,
                    max_steps=3,
                    post_screenshot_wait_seconds=0,
                ),
                run_video_recorder=FakeRunVideoRecorder(events),
            ).run(ReplayAgent(actions))

            self.assertTrue(result.completed)
            self.assertEqual(events[0], "run_video_start")
            self.assertLess(events.index("action_mark:0"), events.index("execute"))
            self.assertLess(events.index("execute"), events.index("action_finish:0"))
            self.assertLess(events.index("screenshot", 2), events.index("evidence_finish:0"))
            self.assertEqual(events[-1], "run_video_stop")
            records = [
                json.loads(line)
                for line in (out_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertNotIn(
                '"status": "pending"',
                (out_dir / "trace.jsonl").read_text(encoding="utf-8"),
            )
            self.assertEqual(records[0]["video"]["status"], "ok")
            self.assertEqual(records[0]["video"]["duration_seconds"], 5.0)
            self.assertEqual(records[1]["video"]["status"], "ok")
            self.assertEqual(records[2]["video"]["status"], "ok")
            self.assertTrue((out_dir / "videos" / "run.mp4").exists())
            self.assertTrue((out_dir / "videos" / "step_000_CLICK.mp4").exists())
            self.assertTrue((out_dir / "videos" / "step_001_WAIT.mp4").exists())
            self.assertTrue((out_dir / "videos" / "step_002_COMPLETE.mp4").exists())

    def test_continuous_video_marks_after_click_safety_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actions = root / "actions.txt"
            actions.write_text(
                "CLICK(540, 960)\nCOMPLETE done\n",
                encoding="utf-8",
            )
            events: list[str] = []

            result = ProBenchRunner(
                device=SafetyEventDevice(events),
                config=RunConfig(
                    instruction="video marker order",
                    package="com.example",
                    out_dir=root / "run",
                    max_steps=2,
                    post_screenshot_wait_seconds=0,
                ),
                run_video_recorder=FakeRunVideoRecorder(events),
            ).run(ReplayAgent(actions))

            self.assertTrue(result.completed)
            first_mark = events.index("action_mark:0")
            self.assertEqual(events[:first_mark].count("ui_hierarchy"), 2)
            self.assertLess(first_mark, events.index("execute"))
            self.assertLess(events.index("execute"), events.index("action_finish:0"))

    def test_non_click_action_skips_redundant_safety_hierarchy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actions = root / "actions.txt"
            actions.write_text("WAIT 0\nCOMPLETE done\n", encoding="utf-8")
            events: list[str] = []

            result = ProBenchRunner(
                device=SafetyEventDevice(events),
                config=RunConfig(
                    instruction="non-click safety",
                    package="com.example",
                    out_dir=root / "run",
                    max_steps=2,
                    post_screenshot_wait_seconds=0,
                ),
                run_video_recorder=FakeRunVideoRecorder(events),
            ).run(ReplayAgent(actions))

            self.assertTrue(result.completed)
            first_mark = events.index("action_mark:0")
            self.assertEqual(events[:first_mark].count("ui_hierarchy"), 1)

    def test_parse_error_still_captures_post_screenshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actions = root / "actions.txt"
            actions.write_text("NOT_AN_ACTION\n", encoding="utf-8")
            out_dir = root / "run"

            result = ProBenchRunner(
                device=FakeDeviceController(package="com.example"),
                config=RunConfig(
                    instruction="invalid action",
                    package="com.example",
                    out_dir=out_dir,
                    post_screenshot_wait_seconds=0,
                ),
            ).run(ReplayAgent(actions))

            self.assertFalse(result.completed)
            record = json.loads(
                (out_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertEqual(record["status"], "error")
            self.assertEqual(record["screenshots"]["pre"]["status"], "ok")
            self.assertEqual(record["screenshots"]["post"]["status"], "ok")
            self.assertTrue((out_dir / "screenshots" / "step_000_post.png").exists())

    def test_model_error_writes_terminal_trace_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            events: list[str] = []
            result = ProBenchRunner(
                device=FakeDeviceController(package="com.example"),
                config=RunConfig(
                    instruction="model failure",
                    package="com.example",
                    out_dir=out_dir,
                    post_screenshot_wait_seconds=0,
                ),
                run_video_recorder=FakeRunVideoRecorder(events),
            ).run(FailingModelAgent())

            self.assertFalse(result.completed)
            self.assertEqual(result.reason, "error")
            record = json.loads(
                (out_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0]
            )
            summary = json.loads(
                (out_dir / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(record["status"], "error")
            self.assertEqual(record["error"], "invalid model JSON")
            self.assertEqual(record["model_response"], FailingModelAgent.last_response)
            self.assertEqual(record["video"]["status"], "ok")
            self.assertTrue(
                (out_dir / "videos" / "step_000_ERROR.mp4").exists()
            )
            self.assertEqual(summary["reason"], "error")


if __name__ == "__main__":
    unittest.main()
