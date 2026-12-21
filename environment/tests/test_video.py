from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from probench_env.video import ScrcpyRunVideoRecorder, ScrcpyStepVideoRecorder


class FakeClockSession:
    def __init__(self, elapsed: float):
        self.elapsed = elapsed

    def elapsed_seconds(self) -> float:
        return self.elapsed


class ScrcpyStepVideoRecorderTest(unittest.TestCase):
    def test_records_and_pads_static_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scrcpy = self._executable(
                root / "scrcpy",
                """#!/usr/bin/env python3
import signal
import sys
import time
from pathlib import Path

args = sys.argv[1:]
output = Path(args[args.index("--record") + 1])
output.write_bytes(b"raw-video")
print(f"INFO: Recording started to mp4 file: {output}", flush=True)
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
while True:
    time.sleep(0.05)
""",
            )
            ffprobe = self._executable(
                root / "ffprobe",
                """#!/usr/bin/env python3
import json
import sys
from pathlib import Path

is_raw = ".scrcpy-" in Path(sys.argv[-1]).name
print(json.dumps({
    "streams": [{
        "codec_name": "h264",
        "width": 1080,
        "height": 2340,
        "avg_frame_rate": "10/1" if is_raw else "30/1",
        "nb_read_frames": "1" if is_raw else "15"
    }],
    "format": {"duration": "0.1" if is_raw else "0.5"}
}))
""",
            )
            ffmpeg = self._executable(
                root / "ffmpeg",
                """#!/usr/bin/env python3
import sys
from pathlib import Path

Path(sys.argv[-1]).write_bytes(b"padded-video")
""",
            )
            output = root / "step_000.mp4"
            recorder = ScrcpyStepVideoRecorder(
                serial="fake-device",
                scrcpy_path=str(scrcpy),
                ffmpeg_path=str(ffmpeg),
                ffprobe_path=str(ffprobe),
                startup_timeout_seconds=5,
                stop_timeout_seconds=2,
            )

            recorder.start_step(0, output)
            time.sleep(0.5)
            metadata = recorder.stop_step()

            self.assertEqual(output.read_bytes(), b"padded-video")
            self.assertEqual(metadata["backend"], "scrcpy")
            self.assertTrue(metadata["timing_padded"])
            self.assertEqual(metadata["source_duration_seconds"], 0.1)
            self.assertEqual(metadata["media_duration_seconds"], 0.5)
            self.assertEqual(metadata["frame_count"], 15)
            self.assertFalse(list(root.glob(".step_000.scrcpy-*.mp4")))

    def test_run_clip_covers_full_action_lifecycle(self) -> None:
        recorder = object.__new__(ScrcpyRunVideoRecorder)
        recorder.clip_before_seconds = 2.5
        recorder.clip_after_seconds = 2.5
        recorder._active = True
        recorder._source_path = Path("/tmp/run.mp4")
        recorder._markers = {}
        recorder._session = FakeClockSession(elapsed=10.0)

        recorder.mark_action(3, "/tmp/step_003_WAIT.mp4")
        recorder._session.elapsed = 14.0
        marker = recorder.finish_action(3)
        recorder._session.elapsed = 15.0
        marker = recorder.finish_evidence(3)

        self.assertEqual(marker["action_offset_seconds"], 10.0)
        self.assertEqual(marker["action_end_offset_seconds"], 14.0)
        self.assertEqual(marker["action_duration_seconds"], 4.0)
        self.assertEqual(marker["evidence_end_offset_seconds"], 15.0)
        self.assertEqual(marker["evidence_span_seconds"], 5.0)
        self.assertEqual(
            recorder._clip_bounds(recorder._markers[3], source_duration=30.0),
            (7.5, 17.5),
        )

    @staticmethod
    def _executable(path: Path, source: str) -> Path:
        path.write_text(source, encoding="utf-8")
        path.chmod(0o755)
        return path


if __name__ == "__main__":
    unittest.main()
