from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class TraceWriter:
    def __init__(self, out_dir: str | Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.screenshot_dir = self.out_dir / "screenshots"
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.out_dir / "trace.jsonl"
        self.summary_path = self.out_dir / "summary.json"
        self._handle = self.trace_path.open("w", encoding="utf-8")

    def screenshot_path(self, step: int) -> Path:
        return self.screenshot_dir / f"step_{step:03d}.png"

    def pre_screenshot_path(self, step: int) -> Path:
        return self.screenshot_path(step)

    def post_screenshot_path(self, step: int) -> Path:
        return self.screenshot_dir / f"step_{step:03d}_post.png"

    def video_path(self, step: int, action_type: str | None = None) -> Path:
        video_dir = self.out_dir / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        action_suffix = f"_{action_type.upper()}" if action_type else ""
        return video_dir / f"step_{step:03d}{action_suffix}.mp4"

    def run_video_path(self) -> Path:
        video_dir = self.out_dir / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        return video_dir / "run.mp4"

    def write_step(self, record: dict[str, Any]) -> None:
        payload = {"timestamp": time.time(), **record}
        self._handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._handle.flush()

    def write_summary(self, summary: dict[str, Any]) -> None:
        self.summary_path.write_text(
            json.dumps({"timestamp": time.time(), **summary}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def update_step_videos(self, videos: dict[int, dict[str, Any]]) -> None:
        if not videos:
            return
        self._handle.flush()
        records = [
            json.loads(line)
            for line in self.trace_path.read_text(encoding="utf-8").splitlines()
        ]
        for record in records:
            self._replace_video_metadata(record, videos)
        replacement = self.trace_path.with_suffix(".jsonl.tmp")
        replacement.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        replacement.replace(self.trace_path)

    @classmethod
    def _replace_video_metadata(
        cls,
        value: Any,
        videos: dict[int, dict[str, Any]],
    ) -> None:
        if isinstance(value, dict):
            step = value.get("step")
            if step in videos and "video" in value:
                value["video"] = videos[step]
            for child in value.values():
                cls._replace_video_metadata(child, videos)
        elif isinstance(value, list):
            for child in value:
                cls._replace_video_metadata(child, videos)

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        self.close()
