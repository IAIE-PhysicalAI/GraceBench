from __future__ import annotations

import json
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol


class VideoCaptureError(RuntimeError):
    """Raised when a step video cannot be captured or saved."""


class StepVideoRecorder(Protocol):
    """Pluggable recorder for one video file per agent step."""

    def start_step(self, step: int, output_path: str | Path) -> None:
        """Start recording before the step begins."""

    def stop_step(self) -> dict[str, Any]:
        """Stop recording after the step ends and return trace metadata."""


class RunVideoRecorder(Protocol):
    """Records one continuous run and derives clips around device actions."""

    def start_run(self, output_path: str | Path) -> None:
        """Start recording before the agent run begins."""

    def mark_action(self, step: int, output_path: str | Path) -> dict[str, Any]:
        """Mark the instant immediately before an ADB action is executed."""

    def finish_action(self, step: int) -> dict[str, Any]:
        """Mark the instant when the device action finishes."""

    def finish_evidence(self, step: int) -> dict[str, Any]:
        """Mark the instant when post-action evidence capture finishes."""

    def stop_run(self) -> dict[str, Any]:
        """Finalize the source video and create all marked step clips."""

    def abort_run(self) -> None:
        """Best-effort cleanup when the agent run exits unexpectedly."""


class ScrcpyStepVideoRecorder:
    """Records each step through scrcpy and preserves its wall-clock duration."""

    def __init__(
        self,
        serial: str | None = None,
        *,
        scrcpy_path: str = "scrcpy",
        ffmpeg_path: str = "ffmpeg",
        ffprobe_path: str = "ffprobe",
        max_fps: int = 30,
        bit_rate: int = 4_000_000,
        video_encoder: str | None = None,
        time_limit_seconds: int = 180,
        startup_timeout_seconds: float = 10.0,
        stop_timeout_seconds: float = 10.0,
        probe_timeout_seconds: float = 30.0,
        padding_threshold_seconds: float = 0.25,
        normalize_timeline: bool = False,
    ):
        self.scrcpy_path = _require_executable(scrcpy_path, "scrcpy")
        self.ffmpeg_path = _require_executable(ffmpeg_path, "FFmpeg")
        self.ffprobe_path = _require_executable(ffprobe_path, "FFprobe")
        if max_fps <= 0:
            raise ValueError("max_fps must be positive")
        if bit_rate <= 0:
            raise ValueError("bit_rate must be positive")
        if time_limit_seconds <= 0:
            raise ValueError("time_limit_seconds must be positive")

        self.serial = serial
        self.max_fps = max_fps
        self.bit_rate = bit_rate
        self.video_encoder = video_encoder
        self.time_limit_seconds = time_limit_seconds
        self.startup_timeout_seconds = max(0.1, startup_timeout_seconds)
        self.stop_timeout_seconds = max(0.1, stop_timeout_seconds)
        self.probe_timeout_seconds = max(1.0, probe_timeout_seconds)
        self.padding_threshold_seconds = max(0.0, padding_threshold_seconds)
        self.normalize_timeline = normalize_timeline
        self._process: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._recording_started: threading.Event | None = None
        self._logs: list[str] = []
        self._output_path: Path | None = None
        self._raw_path: Path | None = None
        self._started_at: float | None = None
        self._started_monotonic: float | None = None

    def elapsed_seconds(self) -> float:
        if self._started_monotonic is None:
            raise VideoCaptureError("No step recording is active")
        return max(0.0, time.monotonic() - self._started_monotonic)

    def start_step(self, step: int, output_path: str | Path) -> None:
        if self._process is not None:
            raise VideoCaptureError("A step recording is already active")

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw_path = target.with_name(
            f".{target.stem}.scrcpy-{uuid.uuid4().hex}{target.suffix}"
        )
        command = [
            self.scrcpy_path,
            "--no-control",
            "--no-audio",
            "--no-window",
            "--record",
            str(raw_path),
            f"--time-limit={self.time_limit_seconds}",
            f"--max-fps={self.max_fps}",
            f"--video-bit-rate={self.bit_rate}",
            "--video-codec=h264",
        ]
        if self.serial:
            command.extend(["--serial", self.serial])
        if self.video_encoder:
            command.append(f"--video-encoder={self.video_encoder}")

        self._output_path = target
        self._raw_path = raw_path
        self._logs = []
        self._recording_started = threading.Event()
        self._process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._reader_thread = threading.Thread(
            target=self._read_process_output,
            name=f"probench-scrcpy-{step:03d}",
            daemon=True,
        )
        self._reader_thread.start()

        deadline = time.monotonic() + self.startup_timeout_seconds
        while time.monotonic() < deadline:
            log_ready = self._recording_started.wait(timeout=0.05)
            file_ready = raw_path.is_file() and raw_path.stat().st_size > 0
            if log_ready or file_ready:
                self._started_at = time.time()
                self._started_monotonic = time.monotonic()
                return
            if self._process.poll() is not None:
                break

        return_code = self._process.poll()
        default_error = "scrcpy did not report that recording started"
        if return_code is not None:
            default_error += f" (exit code {return_code})"
        error = self._log_detail(default_error)
        self._terminate_process()
        self._cleanup_files()
        self._reset()
        raise VideoCaptureError(error)

    def stop_step(self) -> dict[str, Any]:
        process = self._process
        output_path = self._output_path
        raw_path = self._raw_path
        started_at = self._started_at
        started_monotonic = self._started_monotonic
        if (
            process is None
            or output_path is None
            or raw_path is None
            or started_at is None
            or started_monotonic is None
        ):
            raise VideoCaptureError("No step recording is active")

        ended_at = time.time()
        wall_duration = max(0.0, time.monotonic() - started_monotonic)
        try:
            self._terminate_process()
            if not raw_path.is_file() or raw_path.stat().st_size == 0:
                raise VideoCaptureError(self._log_detail("scrcpy produced no video"))

            source = self._probe_video(raw_path)
            source_duration = float(source["duration_seconds"])
            tail_padding = max(0.0, wall_duration - source_duration)
            timing_padded = tail_padding > self.padding_threshold_seconds
            timeline_normalized = self.normalize_timeline or timing_padded
            if timeline_normalized:
                self._normalize_timeline(
                    source_path=raw_path,
                    output_path=output_path,
                    target_duration=max(wall_duration, source_duration),
                    tail_padding=tail_padding,
                )
            else:
                output_path.unlink(missing_ok=True)
                raw_path.replace(output_path)

            final = self._probe_video(output_path)
            return {
                "backend": "scrcpy",
                "path": str(output_path),
                "started_at": started_at,
                "ended_at": ended_at,
                "duration_seconds": round(wall_duration, 4),
                "media_duration_seconds": final["duration_seconds"],
                "source_duration_seconds": source["duration_seconds"],
                "tail_padding_seconds": round(tail_padding, 4) if timing_padded else 0.0,
                "timing_padded": timing_padded,
                "timeline_normalized": timeline_normalized,
                "size_bytes": output_path.stat().st_size,
                "frame_count": final["frame_count"],
                "average_fps": final["average_fps"],
                "width": final["width"],
                "height": final["height"],
                "codec": final["codec"],
                "video_encoder": self.video_encoder,
            }
        except Exception:
            if raw_path.is_file():
                output_path.unlink(missing_ok=True)
                raw_path.replace(output_path)
            raise
        finally:
            raw_path.unlink(missing_ok=True)
            self._reset()

    def _read_process_output(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        for raw_line in process.stdout:
            line = raw_line.rstrip()
            self._logs.append(line)
            if len(self._logs) > 100:
                del self._logs[:-100]
            if "Recording started to " in line:
                assert self._recording_started is not None
                self._recording_started.set()

    def _terminate_process(self) -> None:
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=self.stop_timeout_seconds)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=1)

    def _probe_video(self, path: Path) -> dict[str, Any]:
        result = subprocess.run(
            [
                self.ffprobe_path,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                (
                    "stream=codec_name,width,height,avg_frame_rate,nb_frames:"
                    "format=duration"
                ),
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=self.probe_timeout_seconds,
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            raise VideoCaptureError(f"FFprobe failed to inspect step video: {detail}")
        try:
            payload = json.loads(result.stdout)
            stream = payload["streams"][0]
            duration = float(payload["format"]["duration"])
            frame_count = int(stream.get("nb_read_frames") or stream.get("nb_frames") or 0)
            frame_rate = float(Fraction(stream.get("avg_frame_rate", "0/1")))
            return {
                "duration_seconds": round(duration, 4),
                "frame_count": frame_count,
                "average_fps": round(frame_rate, 3),
                "width": int(stream["width"]),
                "height": int(stream["height"]),
                "codec": str(stream["codec_name"]),
            }
        except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise VideoCaptureError("FFprobe returned invalid video metadata") from exc

    def _normalize_timeline(
        self,
        *,
        source_path: Path,
        output_path: Path,
        target_duration: float,
        tail_padding: float,
    ) -> None:
        output_path.unlink(missing_ok=True)
        result = subprocess.run(
            [
                self.ffmpeg_path,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source_path),
                "-vf",
                (
                    f"fps=fps={self.max_fps}:round=near,"
                    f"tpad=stop_mode=clone:stop_duration={tail_padding:.6f}"
                ),
                "-t",
                f"{target_duration:.6f}",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ],
            capture_output=True,
            text=True,
            timeout=max(30.0, target_duration * 2),
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            raise VideoCaptureError(f"FFmpeg failed to pad step video: {detail}")
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise VideoCaptureError(f"Step video is empty: {output_path}")

    def _log_detail(self, default: str) -> str:
        details = "\n".join(line for line in self._logs[-10:] if line)
        return f"{default}: {details}" if details else default

    def _cleanup_files(self) -> None:
        if self._raw_path is not None:
            self._raw_path.unlink(missing_ok=True)

    def _reset(self) -> None:
        self._process = None
        self._reader_thread = None
        self._recording_started = None
        self._logs = []
        self._output_path = None
        self._raw_path = None
        self._started_at = None
        self._started_monotonic = None


class ScrcpyRunVideoRecorder:
    """Records scrcpy once and slices clips around actual device actions."""

    def __init__(
        self,
        serial: str | None = None,
        *,
        scrcpy_path: str = "scrcpy",
        ffmpeg_path: str = "ffmpeg",
        ffprobe_path: str = "ffprobe",
        max_fps: int = 30,
        bit_rate: int = 4_000_000,
        video_encoder: str | None = None,
        time_limit_seconds: int = 1800,
        clip_before_seconds: float = 2.5,
        clip_after_seconds: float = 2.5,
        slice_workers: int = 2,
    ):
        if clip_before_seconds < 0 or clip_after_seconds < 0:
            raise ValueError("clip durations cannot be negative")
        if clip_before_seconds + clip_after_seconds <= 0:
            raise ValueError("the action clip window must be positive")
        if slice_workers <= 0:
            raise ValueError("slice_workers must be positive")

        self.clip_before_seconds = clip_before_seconds
        self.clip_after_seconds = clip_after_seconds
        self.slice_workers = slice_workers
        self._session = ScrcpyStepVideoRecorder(
            serial=serial,
            scrcpy_path=scrcpy_path,
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            max_fps=max_fps,
            bit_rate=bit_rate,
            video_encoder=video_encoder,
            time_limit_seconds=time_limit_seconds,
            normalize_timeline=True,
        )
        self._source_path: Path | None = None
        self._markers: dict[int, dict[str, Any]] = {}
        self._active = False

    def start_run(self, output_path: str | Path) -> None:
        if self._active:
            raise VideoCaptureError("A run recording is already active")
        source_path = Path(output_path)
        source_path.parent.mkdir(parents=True, exist_ok=True)
        self._markers = {}
        self._source_path = source_path
        self._session.start_step(-1, source_path)
        self._active = True

    def mark_action(self, step: int, output_path: str | Path) -> dict[str, Any]:
        if not self._active or self._source_path is None:
            raise VideoCaptureError("No run recording is active")
        target = Path(output_path)
        marker = {
            "step": step,
            "path": str(target),
            "source_path": str(self._source_path),
            "action_offset_seconds": round(self._session.elapsed_seconds(), 6),
            "clip_before_seconds": self.clip_before_seconds,
            "clip_after_seconds": self.clip_after_seconds,
        }
        self._markers[step] = marker
        return {
            "status": "pending",
            **marker,
        }

    def finish_action(self, step: int) -> dict[str, Any]:
        if not self._active or self._source_path is None:
            raise VideoCaptureError("No run recording is active")
        marker = self._markers.get(step)
        if marker is None:
            raise VideoCaptureError(f"No action marker exists for step {step}")
        action_end = round(self._session.elapsed_seconds(), 6)
        action_start = float(marker["action_offset_seconds"])
        marker["action_end_offset_seconds"] = action_end
        marker["action_duration_seconds"] = round(
            max(0.0, action_end - action_start),
            6,
        )
        return {
            "status": "pending",
            **marker,
        }

    def finish_evidence(self, step: int) -> dict[str, Any]:
        if not self._active or self._source_path is None:
            raise VideoCaptureError("No run recording is active")
        marker = self._markers.get(step)
        if marker is None:
            raise VideoCaptureError(f"No action marker exists for step {step}")
        evidence_end = round(self._session.elapsed_seconds(), 6)
        action_start = float(marker["action_offset_seconds"])
        marker["evidence_end_offset_seconds"] = evidence_end
        marker["evidence_span_seconds"] = round(
            max(0.0, evidence_end - action_start),
            6,
        )
        return {
            "status": "pending",
            **marker,
        }

    def stop_run(self) -> dict[str, Any]:
        if not self._active or self._source_path is None:
            raise VideoCaptureError("No run recording is active")

        try:
            if self._markers:
                last_evidence_end = max(
                    marker.get(
                        "evidence_end_offset_seconds",
                        marker.get(
                            "action_end_offset_seconds",
                            marker["action_offset_seconds"],
                        ),
                    )
                    for marker in self._markers.values()
                )
                remaining = (
                    last_evidence_end
                    + self.clip_after_seconds
                    - self._session.elapsed_seconds()
                )
                if remaining > 0:
                    time.sleep(remaining)

            source_metadata = self._session.stop_step()
            source_duration = float(source_metadata["media_duration_seconds"])
            step_results = self._slice_all(source_duration)
            return {
                "status": "ok",
                "source": source_metadata,
                "steps": step_results,
                "clip_before_seconds": self.clip_before_seconds,
                "clip_after_seconds": self.clip_after_seconds,
            }
        finally:
            self._active = False
            self._source_path = None
            self._markers = {}

    def abort_run(self) -> None:
        if not self._active:
            return
        try:
            self._session.stop_step()
        except Exception:  # noqa: BLE001 - abort is best-effort cleanup.
            pass
        finally:
            self._active = False
            self._source_path = None
            self._markers = {}

    def _slice_all(self, source_duration: float) -> dict[int, dict[str, Any]]:
        if self._source_path is None or not self._markers:
            return {}
        workers = min(self.slice_workers, len(self._markers))
        results: dict[int, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._slice_action, marker, source_duration): step
                for step, marker in self._markers.items()
            }
            for future in as_completed(futures):
                step = futures[future]
                marker = self._markers[step]
                try:
                    results[step] = future.result()
                except Exception as exc:  # noqa: BLE001 - preserve other clips.
                    results[step] = {
                        "status": "error",
                        **marker,
                        "error": str(exc),
                    }
        return results

    def _slice_action(
        self,
        marker: dict[str, Any],
        source_duration: float,
    ) -> dict[str, Any]:
        assert self._source_path is not None
        output_path = Path(marker["path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.unlink(missing_ok=True)
        clip_start, clip_end = self._clip_bounds(marker, source_duration)
        clip_duration = max(0.0, clip_end - clip_start)
        if clip_duration <= 0:
            raise VideoCaptureError("Action marker is outside the source video")

        result = subprocess.run(
            [
                self._session.ffmpeg_path,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{clip_start:.6f}",
                "-i",
                str(self._source_path),
                "-t",
                f"{clip_duration:.6f}",
                "-map",
                "0:v:0",
                "-an",
                "-r",
                str(self._session.max_fps),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ],
            capture_output=True,
            text=True,
            timeout=max(30.0, clip_duration * 4),
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            raise VideoCaptureError(f"FFmpeg failed to slice action video: {detail}")
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise VideoCaptureError(f"Action video is empty: {output_path}")

        metadata = self._session._probe_video(output_path)
        return {
            "status": "ok",
            **marker,
            "clip_start_seconds": round(clip_start, 4),
            "clip_end_seconds": round(clip_end, 4),
            "duration_seconds": metadata["duration_seconds"],
            "size_bytes": output_path.stat().st_size,
            "frame_count": metadata["frame_count"],
            "average_fps": metadata["average_fps"],
            "width": metadata["width"],
            "height": metadata["height"],
            "codec": metadata["codec"],
        }

    def _clip_bounds(
        self,
        marker: dict[str, Any],
        source_duration: float,
    ) -> tuple[float, float]:
        action_start = float(marker["action_offset_seconds"])
        action_end = float(
            marker.get("action_end_offset_seconds", action_start)
        )
        evidence_end = float(
            marker.get("evidence_end_offset_seconds", action_end)
        )
        return (
            max(0.0, action_start - self.clip_before_seconds),
            min(source_duration, evidence_end + self.clip_after_seconds),
        )


class _AdbScreenrecordStepVideoRecorder:
    """Records Android device steps as MP4 files using adb screenrecord."""

    def __init__(
        self,
        serial: str | None = None,
        *,
        adb_path: str = "adb",
        time_limit_seconds: int = 180,
        bit_rate: int | None = None,
        startup_wait_seconds: float = 0.1,
        stop_timeout_seconds: float = 10.0,
    ):
        resolved_adb = shutil.which(adb_path)
        if not resolved_adb:
            raise VideoCaptureError(f"ADB executable not found: {adb_path}")
        if not 1 <= time_limit_seconds <= 180:
            raise ValueError("time_limit_seconds must be between 1 and 180")
        if bit_rate is not None and bit_rate <= 0:
            raise ValueError("bit_rate must be positive")

        self.serial = serial
        self.adb_path = resolved_adb
        self.time_limit_seconds = time_limit_seconds
        self.bit_rate = bit_rate
        self.startup_wait_seconds = max(0.0, startup_wait_seconds)
        self.stop_timeout_seconds = max(0.1, stop_timeout_seconds)
        self._process: subprocess.Popen[bytes] | None = None
        self._output_path: Path | None = None
        self._remote_path: str | None = None
        self._started_at: float | None = None

    def start_step(self, step: int, output_path: str | Path) -> None:
        if self._process is not None:
            raise VideoCaptureError("A step recording is already active")

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        remote_path = f"/sdcard/probench_step_{step:03d}_{uuid.uuid4().hex}.mp4"
        command = self._adb_command(
            "shell",
            "screenrecord",
            f"--time-limit={self.time_limit_seconds}",
        )
        if self.bit_rate is not None:
            command.append(f"--bit-rate={self.bit_rate}")
        command.append(remote_path)

        self._output_path = target
        self._remote_path = remote_path
        self._started_at = time.time()
        self._process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if self.startup_wait_seconds:
            time.sleep(self.startup_wait_seconds)
        if self._process.poll() is not None:
            error = self._read_stderr(self._process)
            self._reset()
            raise VideoCaptureError(f"ADB screenrecord failed to start: {error or 'unknown error'}")

    def stop_step(self) -> dict[str, Any]:
        process = self._process
        output_path = self._output_path
        remote_path = self._remote_path
        started_at = self._started_at
        if process is None or output_path is None or remote_path is None or started_at is None:
            raise VideoCaptureError("No step recording is active")

        try:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=self.stop_timeout_seconds)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=2)

            ended_at = time.time()
            pull = subprocess.run(
                self._adb_command("pull", remote_path, str(output_path)),
                capture_output=True,
                text=True,
                timeout=self.stop_timeout_seconds,
                check=False,
            )
            if pull.returncode != 0:
                detail = pull.stderr.strip() or pull.stdout.strip() or f"exit code {pull.returncode}"
                raise VideoCaptureError(f"Failed to pull step video: {detail}")
            if not output_path.is_file() or output_path.stat().st_size == 0:
                raise VideoCaptureError(f"Step video is empty: {output_path}")

            return {
                "path": str(output_path),
                "started_at": started_at,
                "ended_at": ended_at,
                "duration_seconds": round(ended_at - started_at, 4),
                "size_bytes": output_path.stat().st_size,
            }
        except subprocess.TimeoutExpired as exc:
            raise VideoCaptureError("Timed out while finalizing the step video") from exc
        finally:
            try:
                subprocess.run(
                    self._adb_command("shell", "rm", "-f", remote_path),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=self.stop_timeout_seconds,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
            finally:
                self._reset()

    def _adb_command(self, *args: str) -> list[str]:
        command = [self.adb_path]
        if self.serial:
            command.extend(["-s", self.serial])
        command.extend(args)
        return command

    @staticmethod
    def _read_stderr(process: subprocess.Popen[bytes]) -> str:
        if process.stderr is None:
            return ""
        return process.stderr.read().decode("utf-8", errors="replace").strip()

    def _reset(self) -> None:
        self._process = None
        self._output_path = None
        self._remote_path = None
        self._started_at = None


class _AdbFrameStepVideoRecorder:
    """Fallback recorder for devices without the Android screenrecord binary."""

    def __init__(
        self,
        serial: str | None,
        *,
        adb_path: str,
        ffmpeg_path: str,
        frame_interval_seconds: float,
        capture_timeout_seconds: float,
    ):
        self.serial = serial
        self.adb_path = adb_path
        self.ffmpeg_path = ffmpeg_path
        self.frame_interval_seconds = max(0.1, frame_interval_seconds)
        self.capture_timeout_seconds = max(1.0, capture_timeout_seconds)
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._temp_dir: Path | None = None
        self._output_path: Path | None = None
        self._started_at: float | None = None
        self._frames: list[tuple[Path, float]] = []
        self._capture_errors: list[str] = []

    def start_step(self, step: int, output_path: str | Path) -> None:
        if self._thread is not None:
            raise VideoCaptureError("A step recording is already active")

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._temp_dir = Path(tempfile.mkdtemp(prefix=f"probench_step_{step:03d}_"))
        self._output_path = target
        self._started_at = time.time()
        self._frames = []
        self._capture_errors = []
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"probench-video-{step:03d}",
            daemon=True,
        )
        self._thread.start()

    def stop_step(self) -> dict[str, Any]:
        thread = self._thread
        stop_event = self._stop_event
        temp_dir = self._temp_dir
        output_path = self._output_path
        started_at = self._started_at
        if (
            thread is None
            or stop_event is None
            or temp_dir is None
            or output_path is None
            or started_at is None
        ):
            raise VideoCaptureError("No step recording is active")

        try:
            stop_event.set()
            thread.join(timeout=self.capture_timeout_seconds + 2)
            if thread.is_alive():
                raise VideoCaptureError("Timed out while stopping frame capture")
            ended_at = time.time()
            if not self._frames:
                detail = self._capture_errors[-1] if self._capture_errors else "no frames captured"
                raise VideoCaptureError(f"ADB frame capture failed: {detail}")

            duration_seconds = max(0.04, ended_at - started_at)
            input_frame_rate = len(self._frames) / duration_seconds
            encoded = subprocess.run(
                [
                    self.ffmpeg_path,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-framerate",
                    f"{input_frame_rate:.6f}",
                    "-i",
                    str(temp_dir / "frame_%06d.png"),
                    "-r",
                    "5",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-preset",
                    "veryfast",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ],
                capture_output=True,
                text=True,
                timeout=max(30.0, ended_at - started_at),
                check=False,
            )
            if encoded.returncode != 0:
                detail = encoded.stderr.strip() or encoded.stdout.strip()
                raise VideoCaptureError(f"FFmpeg failed to encode step video: {detail}")
            if not output_path.is_file() or output_path.stat().st_size == 0:
                raise VideoCaptureError(f"Step video is empty: {output_path}")

            return {
                "path": str(output_path),
                "started_at": started_at,
                "ended_at": ended_at,
                "duration_seconds": round(duration_seconds, 4),
                "size_bytes": output_path.stat().st_size,
                "frame_count": len(self._frames),
            }
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
            self._reset()

    def _capture_loop(self) -> None:
        assert self._stop_event is not None
        assert self._temp_dir is not None
        frame_number = 0
        while not self._stop_event.is_set():
            capture_started = time.monotonic()
            try:
                result = subprocess.run(
                    self._adb_command("exec-out", "screencap", "-p"),
                    capture_output=True,
                    timeout=self.capture_timeout_seconds,
                    check=False,
                )
                if result.returncode != 0:
                    detail = result.stderr.decode("utf-8", errors="replace").strip()
                    self._capture_errors.append(detail or f"exit code {result.returncode}")
                elif not result.stdout.startswith(b"\x89PNG\r\n\x1a\n"):
                    self._capture_errors.append("screencap returned invalid PNG data")
                else:
                    frame_path = self._temp_dir / f"frame_{frame_number:06d}.png"
                    frame_path.write_bytes(result.stdout)
                    self._frames.append((frame_path, time.time()))
                    frame_number += 1
            except (OSError, subprocess.TimeoutExpired) as exc:
                self._capture_errors.append(str(exc))

            elapsed = time.monotonic() - capture_started
            self._stop_event.wait(max(0.0, self.frame_interval_seconds - elapsed))

    def _adb_command(self, *args: str) -> list[str]:
        command = [self.adb_path]
        if self.serial:
            command.extend(["-s", self.serial])
        command.extend(args)
        return command

    def _reset(self) -> None:
        self._thread = None
        self._stop_event = None
        self._temp_dir = None
        self._output_path = None
        self._started_at = None
        self._frames = []
        self._capture_errors = []


class AdbStepVideoRecorder:
    """Uses Android screenrecord, with a screencap/FFmpeg fallback."""

    def __init__(
        self,
        serial: str | None = None,
        *,
        adb_path: str = "adb",
        ffmpeg_path: str = "ffmpeg",
        time_limit_seconds: int = 180,
        bit_rate: int | None = None,
        startup_wait_seconds: float = 0.1,
        stop_timeout_seconds: float = 10.0,
        frame_interval_seconds: float = 0.5,
    ):
        resolved_adb = shutil.which(adb_path)
        if not resolved_adb:
            raise VideoCaptureError(f"ADB executable not found: {adb_path}")

        if self._has_screenrecord(resolved_adb, serial):
            self.backend = "adb_screenrecord"
            self._recorder: StepVideoRecorder = _AdbScreenrecordStepVideoRecorder(
                serial=serial,
                adb_path=resolved_adb,
                time_limit_seconds=time_limit_seconds,
                bit_rate=bit_rate,
                startup_wait_seconds=startup_wait_seconds,
                stop_timeout_seconds=stop_timeout_seconds,
            )
            return

        resolved_ffmpeg = self._resolve_ffmpeg(ffmpeg_path)
        if not resolved_ffmpeg:
            raise VideoCaptureError(
                "Device has no screenrecord command and no FFmpeg with image2 support was found. "
                "Install the video extra or pass --video-ffmpeg-path."
            )
        self.backend = "adb_screencap_ffmpeg"
        self._recorder = _AdbFrameStepVideoRecorder(
            serial=serial,
            adb_path=resolved_adb,
            ffmpeg_path=resolved_ffmpeg,
            frame_interval_seconds=frame_interval_seconds,
            capture_timeout_seconds=stop_timeout_seconds,
        )

    def start_step(self, step: int, output_path: str | Path) -> None:
        self._recorder.start_step(step, output_path)

    def stop_step(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            **self._recorder.stop_step(),
        }

    @staticmethod
    def _has_screenrecord(adb_path: str, serial: str | None) -> bool:
        command = [adb_path]
        if serial:
            command.extend(["-s", serial])
        command.extend(["shell", "command", "-v", "screenrecord"])
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0 and bool(result.stdout.strip())

    @classmethod
    def _resolve_ffmpeg(cls, ffmpeg_path: str) -> str | None:
        resolved = shutil.which(ffmpeg_path)
        if resolved and cls._supports_image2(resolved):
            return resolved
        try:
            import imageio_ffmpeg
        except ImportError:
            return None
        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        return bundled if cls._supports_image2(bundled) else None

    @staticmethod
    def _supports_image2(ffmpeg_path: str) -> bool:
        try:
            result = subprocess.run(
                [ffmpeg_path, "-hide_banner", "-formats"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0 and "image2" in (result.stdout + result.stderr)


def _require_executable(path: str, name: str) -> str:
    resolved = shutil.which(path)
    if not resolved:
        raise VideoCaptureError(f"{name} executable not found: {path}")
    return resolved
