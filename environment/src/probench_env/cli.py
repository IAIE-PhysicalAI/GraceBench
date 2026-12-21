from __future__ import annotations

import argparse
import json

from .agent import HumanAgent, ReplayAgent
from .device import AdbDeviceController
from .model_agent import ArkDoubaoAgent, load_env_file
from .runner import ProBenchRunner, RunConfig, timestamped_run_dir
from .video import AdbStepVideoRecorder, ScrcpyRunVideoRecorder, VideoCaptureError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a ProBench-style Android GUI agent loop.")
    parser.add_argument("--instruction", required=True, help="Task instruction for the GUI agent.")
    parser.add_argument("--serial", default=None, help="ADB device serial. Defaults to the first device.")
    parser.add_argument("--package", default=None, help="Target Android package for single-app tasks.")
    parser.add_argument("--launch-activity", default=None, help="Explicit activity, e.g. com.app/.MainActivity.")
    parser.add_argument("--max-steps", type=int, default=15, help="Maximum number of agent steps.")
    parser.add_argument(
        "--out",
        default=None,
        help="Directory for screenshots and traces. Defaults to work/<timestamp>.",
    )
    parser.add_argument("--startup-wait", type=float, default=1.0, help="Seconds to wait after app launch.")
    parser.add_argument(
        "--startup-state",
        choices=["auto", "none", "douyin-recommended-feed"],
        default="auto",
        help="Initial UI state verified before the agent receives its first observation.",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=15.0,
        help="Seconds allowed for initial UI state normalization.",
    )
    parser.add_argument(
        "--no-force-stop",
        action="store_true",
        help="Do not force-stop the target package before launch.",
    )
    parser.add_argument("--strict-single-app", action="store_true", help="Abort if the foreground app changes.")
    parser.add_argument("--dry-run", action="store_true", help="Use a fake device for parser and trace testing.")
    parser.add_argument("--env-file", help="Load model credentials from a .env file.")
    parser.add_argument("--ark-api-base", help="Ark/OpenAI-compatible API base URL.")
    parser.add_argument("--ark-model", help="Ark endpoint or model name.")
    parser.add_argument("--ark-protocol", choices=["responses", "chat_completions"], help="Model API protocol.")
    parser.add_argument("--ark-timeout", type=float, help="Model API timeout in seconds.")
    parser.add_argument("--no-sensitive-click-guard", action="store_true", help="Disable sensitive payment/send click protection.")
    parser.add_argument("--record-video", action="store_true", help="Record one MP4 video for each agent step.")
    parser.add_argument("--video-backend", choices=["auto", "scrcpy", "adb"], default="auto", help="Step video capture backend.")
    parser.add_argument("--video-post-step", type=float, default=0.5, help="Seconds to record after each step finishes.")
    parser.add_argument("--post-screenshot-wait", type=float, default=0.5, help="Seconds to wait before the post-action screenshot.")
    parser.add_argument("--video-time-limit", type=int, default=180, help="Maximum seconds for one step video.")
    parser.add_argument("--video-run-time-limit", type=int, default=1800, help="Maximum seconds for one continuous scrcpy recording.")
    parser.add_argument("--video-bit-rate", type=int, help="Video bit rate in bits per second.")
    parser.add_argument("--video-max-fps", type=int, default=30, help="Maximum scrcpy video frame rate.")
    parser.add_argument("--video-encoder", help="Optional scrcpy MediaCodec encoder name.")
    parser.add_argument("--video-clip-before", type=float, default=2.5, help="Seconds retained before each device action.")
    parser.add_argument("--video-clip-after", type=float, default=2.5, help="Seconds retained after each device action.")
    parser.add_argument("--video-slice-workers", type=int, default=2, help="Concurrent FFmpeg step clip jobs.")
    parser.add_argument("--video-scrcpy-path", default="scrcpy", help="scrcpy executable.")
    parser.add_argument("--video-ffmpeg-path", default="ffmpeg", help="FFmpeg executable for devices without screenrecord.")
    parser.add_argument("--video-ffprobe-path", default="ffprobe", help="FFprobe executable for video metadata.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--interactive", action="store_true", help="Type actions manually in the terminal.")
    mode.add_argument("--actions-file", help="Replay one action per line from a text or JSONL file.")
    mode.add_argument("--ark", action="store_true", help="Use Ark/Doubao visual model agent.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.record_video and args.dry_run:
        parser.error("--record-video requires a real Android device")
    if args.env_file:
        load_env_file(args.env_file)

    if args.interactive:
        agent = HumanAgent()
    elif args.actions_file:
        agent = ReplayAgent(args.actions_file)
    else:
        agent = ArkDoubaoAgent.from_env()
        if args.ark_api_base:
            agent.api_base = args.ark_api_base.rstrip("/")
        if args.ark_model:
            agent.model = args.ark_model
        if args.ark_protocol:
            agent.protocol = args.ark_protocol
        if args.ark_timeout:
            agent.timeout_seconds = args.ark_timeout
    if args.dry_run:
        from .fake_device import FakeDeviceController

        device = FakeDeviceController(package=args.package or "fake.app")
    else:
        device = AdbDeviceController(serial=args.serial)
    video_recorder = None
    run_video_recorder = None
    if args.record_video:
        try:
            if args.video_backend in {"auto", "scrcpy"}:
                try:
                    run_video_recorder = ScrcpyRunVideoRecorder(
                        serial=device.serial,
                        scrcpy_path=args.video_scrcpy_path,
                        ffmpeg_path=args.video_ffmpeg_path,
                        ffprobe_path=args.video_ffprobe_path,
                        max_fps=args.video_max_fps,
                        bit_rate=args.video_bit_rate or 4_000_000,
                        video_encoder=args.video_encoder,
                        time_limit_seconds=args.video_run_time_limit,
                        clip_before_seconds=args.video_clip_before,
                        clip_after_seconds=args.video_clip_after,
                        slice_workers=args.video_slice_workers,
                    )
                except VideoCaptureError:
                    if args.video_backend == "scrcpy":
                        raise
            if run_video_recorder is None:
                video_recorder = AdbStepVideoRecorder(
                    serial=device.serial,
                    ffmpeg_path=args.video_ffmpeg_path,
                    time_limit_seconds=args.video_time_limit,
                    bit_rate=args.video_bit_rate,
                )
        except (ValueError, VideoCaptureError) as exc:
            parser.error(str(exc))
    runner = ProBenchRunner(
        device=device,
        config=RunConfig(
            instruction=args.instruction,
            out_dir=args.out or timestamped_run_dir(),
            package=args.package,
            launch_activity=args.launch_activity,
            max_steps=args.max_steps,
            strict_single_app=args.strict_single_app,
            startup_wait_seconds=args.startup_wait,
            force_stop_before_launch=not args.no_force_stop,
            startup_state=args.startup_state,
            startup_timeout_seconds=args.startup_timeout,
            sensitive_click_guard=not args.no_sensitive_click_guard,
            video_post_step_seconds=args.video_post_step,
            post_screenshot_wait_seconds=args.post_screenshot_wait,
        ),
        video_recorder=video_recorder,
        run_video_recorder=run_video_recorder,
    )
    result = runner.run(agent)
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
    return 0 if result.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
