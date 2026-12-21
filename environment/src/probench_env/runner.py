from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .action import Action, ActionParseError, ActionType, parse_action
from .device import AdbDeviceController, DeviceExecutionError
from .model_agent import ModelAgentError
from .safety import check_sensitive_click
from .startup import prepare_startup
from .trace import TraceWriter
from .ui_tree import extract_ui_elements
from .video import RunVideoRecorder, StepVideoRecorder


def timestamped_run_dir() -> Path:
    return Path("work") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def compact_history(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "step": record.get("step"),
            "status": record.get("status"),
            "parsed_action": record.get("parsed_action"),
            "error": record.get("error"),
        }
        for record in records[-8:]
    ]


@dataclass
class Observation:
    instruction: str
    screenshot_path: str
    step: int
    width: int
    height: int
    history: list[dict[str, Any]] = field(default_factory=list)
    foreground_package: str | None = None
    ui_elements: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction,
            "screenshot_path": self.screenshot_path,
            "step": self.step,
            "width": self.width,
            "height": self.height,
            "history": self.history,
            "foreground_package": self.foreground_package,
            "ui_elements": self.ui_elements,
        }


@dataclass
class RunConfig:
    instruction: str
    out_dir: str | Path = field(default_factory=timestamped_run_dir)
    package: str | None = None
    launch_activity: str | None = None
    max_steps: int = 15
    strict_single_app: bool = False
    startup_wait_seconds: float = 1.0
    force_stop_before_launch: bool = True
    startup_state: str = "auto"
    startup_timeout_seconds: float = 15.0
    startup_poll_interval_seconds: float = 0.5
    sensitive_click_guard: bool = True
    video_post_step_seconds: float = 0.5
    post_screenshot_wait_seconds: float = 0.5


@dataclass
class RunResult:
    completed: bool
    reason: str
    steps: int
    out_dir: str
    trace_path: str
    summary_path: str


class ProBenchRunner:
    def __init__(
        self,
        device: AdbDeviceController,
        config: RunConfig,
        video_recorder: StepVideoRecorder | None = None,
        run_video_recorder: RunVideoRecorder | None = None,
    ):
        if video_recorder is not None and run_video_recorder is not None:
            raise ValueError("Use either video_recorder or run_video_recorder, not both")
        self.device = device
        self.config = config
        self.video_recorder = video_recorder
        self.run_video_recorder = run_video_recorder

    def run(self, agent: Any) -> RunResult:
        prepare_input_method = getattr(
            self.device,
            "prepare_input_method",
            None,
        )
        restore_input_method = getattr(
            self.device,
            "restore_input_method",
            None,
        )
        input_method_prepared = False
        if callable(prepare_input_method):
            prepare_input_method()
            input_method_prepared = True
        try:
            return self._run(agent)
        finally:
            if input_method_prepared and callable(restore_input_method):
                restore_input_method()

    def _run(self, agent: Any) -> RunResult:
        history: list[dict[str, Any]] = []
        completed = False
        reason = "max_steps"
        steps_taken = 0

        with TraceWriter(self.config.out_dir) as trace:
            run_video: dict[str, Any] | None = None
            startup: dict[str, Any] = {
                "status": "skipped",
                "reason": "package_not_configured",
            }
            try:
                if self.config.package:
                    try:
                        startup = prepare_startup(
                            self.device,
                            package=self.config.package,
                            activity=self.config.launch_activity,
                            force_stop=self.config.force_stop_before_launch,
                            requested_state=self.config.startup_state,
                            launch_wait_seconds=self.config.startup_wait_seconds,
                            timeout_seconds=self.config.startup_timeout_seconds,
                            poll_interval_seconds=self.config.startup_poll_interval_seconds,
                        )
                    except DeviceExecutionError as exc:
                        reason = "startup_normalization_failed"
                        startup = {
                            "status": "error",
                            "force_stopped": self.config.force_stop_before_launch,
                            "requested_state": self.config.startup_state,
                            "error": str(exc),
                        }
                        trace.write_summary(
                            {
                                "completed": False,
                                "reason": reason,
                                "steps": 0,
                                "instruction": self.config.instruction,
                                "package": self.config.package,
                                "trace_path": str(trace.trace_path),
                                "summary_path": str(trace.summary_path),
                                "startup": startup,
                                "video_capture": False,
                                "run_video": None,
                            }
                        )
                        return RunResult(
                            completed=False,
                            reason=reason,
                            steps=0,
                            out_dir=str(trace.out_dir),
                            trace_path=str(trace.trace_path),
                            summary_path=str(trace.summary_path),
                        )

                run_video = self._start_run_video(trace)
                width, height = self.device.window_size()

                for step in range(self.config.max_steps):
                    step_started_at = time.time()
                    video = self._start_step_video(trace, step)
                    raw_response: str | dict[str, Any] | Action | None = None
                    parsed: Action | None = None
                    execution: dict[str, Any] | None = None
                    status = "ok"
                    error: str | None = None
                    observation: Observation | None = None
                    pre_screenshot: dict[str, Any] | None = None
                    post_screenshot: dict[str, Any] | None = None
                    action_started_at: float | None = None
                    action_ended_at: float | None = None
                    model_response = None
                    model_attempts = None
                    model_format_errors = None

                    try:
                        screenshot_path = trace.pre_screenshot_path(step)
                        self.device.screenshot(screenshot_path)
                        pre_screenshot = {
                            "status": "ok",
                            "path": str(screenshot_path),
                            "captured_at": time.time(),
                        }
                        foreground = self.device.foreground_package()
                        ui_xml = self._ui_hierarchy()
                        observation = Observation(
                            instruction=self.config.instruction,
                            screenshot_path=str(screenshot_path),
                            step=step,
                            width=width,
                            height=height,
                            history=compact_history(history),
                            foreground_package=foreground,
                            ui_elements=extract_ui_elements(ui_xml),
                        )

                        boundary_error = self._single_app_boundary_error(foreground)
                        if boundary_error:
                            reason = boundary_error
                            status = "aborted"
                            error = boundary_error
                        else:
                            try:
                                raw_response = agent.predict(observation)
                                parsed = parse_action(raw_response)
                                if parsed.type is ActionType.COMPLETE:
                                    if self.run_video_recorder is not None:
                                        video = self._mark_run_video_action(
                                            trace,
                                            step,
                                            run_video,
                                            parsed,
                                        )
                                    completed = True
                                    reason = parsed.reason or "agent_completed"
                                    action_started_at = time.time()
                                    try:
                                        execution = self.device.execute(
                                            parsed,
                                            width=width,
                                            height=height,
                                        )
                                    finally:
                                        action_ended_at = time.time()
                                        video = self._finish_run_video_action(
                                            step,
                                            video,
                                        )
                                    steps_taken = step
                                    status = "completed"
                                else:
                                    safety_error = self._safety_error(parsed, width, height)
                                    if safety_error:
                                        if self.run_video_recorder is not None:
                                            video = self._mark_run_video_action(
                                                trace,
                                                step,
                                                run_video,
                                                parsed,
                                            )
                                        video = self._finish_run_video_action(
                                            step,
                                            video,
                                        )
                                        status = "blocked"
                                        error = safety_error
                                        reason = "blocked_sensitive_click"
                                        steps_taken = step
                                    else:
                                        if self.run_video_recorder is not None:
                                            video = self._mark_run_video_action(
                                                trace,
                                                step,
                                                run_video,
                                                parsed,
                                            )
                                        action_started_at = time.time()
                                        try:
                                            execution = self.device.execute(
                                                parsed,
                                                width=width,
                                                height=height,
                                            )
                                        finally:
                                            action_ended_at = time.time()
                                            video = self._finish_run_video_action(
                                                step,
                                                video,
                                            )
                                        steps_taken = step + 1
                            except (
                                ActionParseError,
                                DeviceExecutionError,
                                ModelAgentError,
                            ) as exc:
                                if self.run_video_recorder is not None:
                                    action_started_at = time.time()
                                    video = self._mark_run_video_action(
                                        trace,
                                        step,
                                        run_video,
                                        None,
                                    )
                                    action_ended_at = time.time()
                                    video = self._finish_run_video_action(
                                        step,
                                        video,
                                    )
                                status = "error"
                                error = str(exc)
                                reason = "error"
                            finally:
                                model_response = getattr(agent, "last_response", None)
                                model_attempts = getattr(agent, "last_responses", None)
                                model_format_errors = getattr(
                                    agent,
                                    "last_format_errors",
                                    None,
                                )
                    finally:
                        if observation is not None:
                            post_screenshot = self._capture_post_screenshot(
                                trace,
                                step,
                                wait_for_ui=action_ended_at is not None,
                            )
                        video = self._finish_run_video_evidence(
                            step,
                            video,
                        )
                        video = self._stop_step_video(video)

                    if observation is None:
                        raise DeviceExecutionError(f"Step {step} failed before observation capture")
                    video = self._name_step_video(trace, step, parsed, video)

                    record = {
                        "step": step,
                        "observation": observation.as_dict(),
                        "raw_response": _jsonable(raw_response),
                        "model_response": model_response,
                        "model_attempts": model_attempts,
                        "model_format_errors": model_format_errors,
                        "parsed_action": parsed.as_dict() if parsed else None,
                        "execution": execution,
                        "screenshots": {
                            "pre": pre_screenshot,
                            "post": post_screenshot,
                        },
                        "timing": {
                            "step_started_at": step_started_at,
                            "action_started_at": action_started_at,
                            "action_ended_at": action_ended_at,
                        },
                        "video": video,
                        "status": status,
                        "error": error,
                    }
                    trace.write_step(record)
                    history.append(record)

                    if status in {"error", "blocked", "completed", "aborted"}:
                        break
                else:
                    steps_taken = self.config.max_steps

                run_video = self._stop_run_video(run_video)
                video_updates: dict[int, dict[str, Any]] = {}
                if run_video and isinstance(run_video.get("steps"), dict):
                    video_updates.update(run_video["steps"])
                if run_video and run_video.get("status") == "error":
                    for record in history:
                        current_video = record.get("video")
                        if isinstance(current_video, dict) and current_video.get("status") == "pending":
                            video_updates[record["step"]] = {
                                **current_video,
                                "status": "error",
                                "error": run_video["error"],
                            }
                trace.update_step_videos(video_updates)

                summary = {
                    "completed": completed,
                    "reason": reason,
                    "steps": steps_taken,
                    "instruction": self.config.instruction,
                    "package": self.config.package,
                    "trace_path": str(trace.trace_path),
                    "summary_path": str(trace.summary_path),
                    "startup": startup,
                    "video_capture": (
                        self.video_recorder is not None or self.run_video_recorder is not None
                    ),
                    "run_video": (
                        {key: value for key, value in run_video.items() if key != "steps"}
                        if run_video
                        else None
                    ),
                }
                trace.write_summary(summary)

                return RunResult(
                    completed=completed,
                    reason=reason,
                    steps=steps_taken,
                    out_dir=str(trace.out_dir),
                    trace_path=str(trace.trace_path),
                    summary_path=str(trace.summary_path),
                )
            finally:
                self._abort_run_video()

    def _single_app_boundary_error(self, foreground: str | None) -> str | None:
        if not self.config.strict_single_app or not self.config.package:
            return None
        if foreground is None:
            return "foreground_package_unknown"
        if foreground != self.config.package:
            return f"left_target_app:{foreground}"
        return None

    def _safety_error(self, action: Action, width: int, height: int) -> str | None:
        if (
            not self.config.sensitive_click_guard
            or action.type is not ActionType.CLICK
        ):
            return None
        ui_hierarchy = getattr(self.device, "ui_hierarchy", None)
        if not callable(ui_hierarchy):
            return None
        try:
            decision = check_sensitive_click(
                action=action,
                ui_xml=ui_hierarchy(),
                width=width,
                height=height,
            )
        except Exception:  # noqa: BLE001 - safety should not make benign actions fail.
            return None
        if decision.allowed:
            return None
        return decision.reason or "blocked_sensitive_click"

    def _ui_hierarchy(self) -> str | None:
        ui_hierarchy = getattr(self.device, "ui_hierarchy", None)
        if not callable(ui_hierarchy):
            return None
        try:
            return ui_hierarchy()
        except Exception:  # noqa: BLE001 - screenshots are still useful without XML.
            return None

    def _capture_post_screenshot(
        self,
        trace: TraceWriter,
        step: int,
        *,
        wait_for_ui: bool,
    ) -> dict[str, Any]:
        output_path = trace.post_screenshot_path(step)
        if wait_for_ui:
            time.sleep(max(0.0, self.config.post_screenshot_wait_seconds))
        try:
            self.device.screenshot(output_path)
        except Exception as exc:  # noqa: BLE001 - evidence capture must not change the result.
            return {
                "status": "error",
                "path": str(output_path),
                "error": str(exc),
            }
        return {
            "status": "ok",
            "path": str(output_path),
            "captured_at": time.time(),
        }

    def _start_run_video(self, trace: TraceWriter) -> dict[str, Any] | None:
        if self.run_video_recorder is None:
            return None
        output_path = trace.run_video_path()
        try:
            self.run_video_recorder.start_run(output_path)
        except Exception as exc:  # noqa: BLE001 - evidence capture must not stop the run.
            return {
                "status": "error",
                "path": str(output_path),
                "error": str(exc),
            }
        return {
            "status": "recording",
            "path": str(output_path),
        }

    def _mark_run_video_action(
        self,
        trace: TraceWriter,
        step: int,
        run_video: dict[str, Any] | None,
        action: Action | None,
    ) -> dict[str, Any] | None:
        if self.run_video_recorder is None or run_video is None:
            return None
        output_path = trace.video_path(
            step,
            action.type.value if action is not None else "ERROR",
        )
        if run_video.get("status") != "recording":
            return {
                "status": "error",
                "path": str(output_path),
                "source_path": run_video.get("path"),
                "error": run_video.get("error", "run video recording is unavailable"),
            }
        try:
            return self.run_video_recorder.mark_action(step, output_path)
        except Exception as exc:  # noqa: BLE001 - evidence capture must not stop the run.
            return {
                "status": "error",
                "path": str(output_path),
                "source_path": run_video.get("path"),
                "error": str(exc),
            }

    def _finish_run_video_action(
        self,
        step: int,
        video: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if (
            self.run_video_recorder is None
            or video is None
            or video.get("status") != "pending"
        ):
            return video
        finish_action = getattr(self.run_video_recorder, "finish_action", None)
        if not callable(finish_action):
            return video
        try:
            return finish_action(step)
        except Exception as exc:  # noqa: BLE001 - evidence capture must not stop the run.
            return {
                **video,
                "status": "error",
                "error": str(exc),
            }

    def _finish_run_video_evidence(
        self,
        step: int,
        video: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if (
            self.run_video_recorder is None
            or video is None
            or video.get("status") != "pending"
        ):
            return video
        finish_evidence = getattr(
            self.run_video_recorder,
            "finish_evidence",
            None,
        )
        if not callable(finish_evidence):
            return video
        try:
            return finish_evidence(step)
        except Exception as exc:  # noqa: BLE001 - evidence capture must not stop the run.
            return {
                **video,
                "status": "error",
                "error": str(exc),
            }

    def _name_step_video(
        self,
        trace: TraceWriter,
        step: int,
        action: Action | None,
        video: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if (
            self.video_recorder is None
            or action is None
            or video is None
            or video.get("status") != "ok"
        ):
            return video
        source_path = Path(video["path"])
        target_path = trace.video_path(step, action.type.value)
        if source_path != target_path:
            target_path.unlink(missing_ok=True)
            source_path.replace(target_path)
        return {
            **video,
            "path": str(target_path),
        }

    def _stop_run_video(self, run_video: dict[str, Any] | None) -> dict[str, Any] | None:
        if (
            self.run_video_recorder is None
            or run_video is None
            or run_video.get("status") != "recording"
        ):
            return run_video
        try:
            return self.run_video_recorder.stop_run()
        except Exception as exc:  # noqa: BLE001 - evidence capture must not stop the run.
            return {
                "status": "error",
                "path": run_video["path"],
                "error": str(exc),
            }

    def _abort_run_video(self) -> None:
        if self.run_video_recorder is None:
            return
        try:
            self.run_video_recorder.abort_run()
        except Exception:  # noqa: BLE001 - preserve the original run error.
            pass

    def _start_step_video(self, trace: TraceWriter, step: int) -> dict[str, Any] | None:
        if self.video_recorder is None:
            return None
        output_path = trace.video_path(step)
        try:
            self.video_recorder.start_step(step, output_path)
        except Exception as exc:  # noqa: BLE001 - evidence capture must not stop the run.
            return {
                "status": "error",
                "path": str(output_path),
                "error": str(exc),
            }
        return {
            "status": "recording",
            "path": str(output_path),
        }

    def _stop_step_video(self, video: dict[str, Any] | None) -> dict[str, Any] | None:
        if video is None or video.get("status") != "recording" or self.video_recorder is None:
            return video
        post_step_seconds = max(0.0, self.config.video_post_step_seconds)
        if post_step_seconds:
            time.sleep(post_step_seconds)
        try:
            metadata = self.video_recorder.stop_step()
        except Exception as exc:  # noqa: BLE001 - evidence capture must not stop the run.
            return {
                "status": "error",
                "path": video["path"],
                "error": str(exc),
            }
        return {
            "status": "ok",
            "path": video["path"],
            **metadata,
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Action):
        return value.as_dict()
    if isinstance(value, (str, int, float, bool, type(None), list, dict)):
        return value
    return repr(value)
