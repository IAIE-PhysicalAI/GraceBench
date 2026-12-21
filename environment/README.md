# ProBench-style GUI Agent Environment

A lightweight Android execution environment for GUI agents, following the ProBench loop:

1. Capture the device screenshot and UI context through ADB.
2. Send the screenshot, task instruction, and action history to the GUI agent.
3. Parse the agent's text action.
4. Convert the action into an Android device command and execute it.
5. Record screenshots, actions, execution results, and termination reason for evaluation.

The action space follows AITW / ProBench:

- `CLICK`
- `SWIPE`
- `TYPE`
- `ENTER`
- `BACK`
- `WAIT`
- `COMPLETE`

`HOME` is intentionally omitted to keep tasks within a single app.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Android platform tools must be installed and `adb devices` must list a device or emulator for live runs.

## Quickstart

Without a connected Android device, verify action parsing and the log format in offline mode:

```bash
probench-env \
  --instruction "Offline loop validation" \
  --package com.example.app \
  --actions-file examples/actions.txt \
  --max-steps 10 \
  --dry-run
```

Interactive mode takes a screenshot at every step and waits for a typed action:

```bash
probench-env \
  --instruction "Open the settings page and check the account state" \
  --package com.example.app \
  --interactive \
  --max-steps 20
```

To replay a fixed action script:

```bash
probench-env \
  --instruction "Complete a fixed flow" \
  --package com.example.app \
  --actions-file examples/actions.txt \
  --max-steps 20
```

## Task Startup State

When `--package` is given, the harness prepares the device before the agent's first observation:

1. `am force-stop <package>`;
2. launch the target app from the launcher;
3. for Douyin, deterministically navigate to the home feed and verify that the top `推荐` tab is selected.

Startup preparation is not written to `trace.jsonl` and does not count toward the agent step budget. The preparation result and harness navigation actions are stored in the `startup` field of `summary.json`. If the recommended feed cannot be confirmed within the timeout, the run ends with `startup_normalization_failed` and the agent receives no observation. When no accessibility tree is available, the harness taps fixed `首页` and `推荐` positions by screen ratio and verifies the target package's main activity; this fallback is recorded as `deterministic_navigation_no_accessibility_tree` and does not call a model to judge the startup state.

Use `--startup-timeout` to adjust the verification timeout. Use `--no-force-stop` or `--startup-state none` only for debugging scenarios that must preserve the current device state.

## Agent Output Format

Recommended JSON:

```json
{"action": "CLICK", "coordinate_space": "pixel", "x": 562, "y": 1895}
```

Loose text is also accepted:

```text
CLICK(562, 1895)
SWIPE(540, 1989, 540, 468, 600)
TYPE "hello world"
WAIT 2
BACK
ENTER
COMPLETE
```

`CLICK` and `SWIPE` use integer pixel coordinates of the device screenshot; normalized or fractional coordinates are not accepted. JSON actions must explicitly set `"coordinate_space": "pixel"`; text actions are parsed as pixels by default. The optional last argument of `SWIPE` is the duration in milliseconds.

Partially AITW-style fields are also accepted:

```json
{
  "action_type": "click",
  "coordinate_space": "pixel",
  "touch_point": [1685, 443]
}
```

Note that AITW-style points use `[y, x]` order; the environment parses `touch_point` / `lift_point` in that order. Plain `x` / `y` fields use `x, y` order. All values are pixels.

## Using as a Library

```python
from probench_env import AdbDeviceController, ProBenchRunner, RunConfig


class MyAgent:
    def predict(self, observation):
        # observation.screenshot_path is the current screenshot;
        # observation.history contains previous steps.
        return {"action": "WAIT", "seconds": 1}


device = AdbDeviceController(serial=None)
runner = ProBenchRunner(
    device=device,
    config=RunConfig(
        instruction="Complete the specified GUI task",
        package="com.example.app",
        max_steps=15,
    ),
)
result = runner.run(MyAgent())
print(result)
```

## Step Video Recording

With a connected Android device, add `--record-video` to generate one MP4 per step:

```bash
brew install scrcpy
pip install -e ".[video]"

probench-env \
  --instruction "Complete the specified GUI task" \
  --serial <device-serial> \
  --package com.example.app \
  --interactive \
  --record-video \
  --video-backend auto \
  --video-max-fps 30 \
  --video-bit-rate 4000000 \
  --video-clip-before 2.5 \
  --video-clip-after 2.5 \
  --post-screenshot-wait 0.5
```

scrcpy is started once for the whole task and produces `videos/run.mp4`. The runner records action start, action end, and post-evidence completion timestamps next to the actual device actions. After the task finishes, it generates consecutively numbered step clips such as `videos/step_000_CLICK.mp4` and `videos/step_001_WAIT.mp4` concurrently. Each clip keeps 2.5 seconds before the action starts, the full action and post-evidence collection, and 2.5 seconds after evidence collection; long actions therefore produce clips longer than 5 seconds. `WAIT`, `COMPLETE`, and actions blocked by the safety policy also keep clips so that step evidence indices stay aligned. Only abnormal steps whose action could not be parsed produce no clip.

`--video-backend auto` prefers continuous scrcpy recording. When scrcpy is unavailable, the environment falls back to native device `screenrecord`, then to ADB continuous screenshots encoded with FFmpeg. Continuous scrcpy recordings are normalized to a constant-frame-rate timeline before slicing, filling gaps where a static screen produced no frames; if the tail is short, the last frame is duplicated to the task's wall-clock duration. Slicing runs after the agent finishes and does not block step decisions or device actions.

When used as a library, a scrcpy recorder can be injected directly:

```python
from probench_env import ProBenchRunner, ScrcpyRunVideoRecorder

recorder = ScrcpyRunVideoRecorder(
    serial=device.serial,
    max_fps=30,
    bit_rate=4_000_000,
)
runner = ProBenchRunner(device=device, config=config, run_video_recorder=recorder)
```

Other recording backends can implement `StepVideoRecorder.start_step(step, output_path)` and `stop_step()`. A recording failure only writes `video.error` for the current step and does not interrupt the agent loop.

## Ark / Doubao Model Agent

The package includes an OpenAI-compatible visual model agent for Ark / Doubao:

```bash
probench-env \
  --instruction "Open the live room, open the gift panel, and select the red-packet gift. Do not tap send, recharge, pay, or confirm." \
  --serial <device-serial> \
  --package com.ss.android.ugc.aweme \
  --max-steps 8 \
  --env-file .env \
  --ark \
  --strict-single-app
```

Supported environment variables:

- `PROBENCH_ARK_API_KEY` / `ARK_API_KEY` / `EXPLORATION_AGENT_API_KEY` / `EXPLORER_VISUAL_ANALYSIS_API_KEY`
- `PROBENCH_ARK_API_BASE` / `ARK_API_BASE` / `EXPLORATION_AGENT_API_BASE` / `EXPLORER_VISUAL_ANALYSIS_API_BASE`
- `PROBENCH_ARK_MODEL` / `ARK_MODEL` / `EXPLORATION_AGENT_MODEL` / `EXPLORER_VISUAL_ANALYSIS_MODEL`
- `PROBENCH_ARK_PROTOCOL`: `responses` or `chat_completions`

Model input contains:

- the current screenshot;
- the task instruction;
- the foreground package name;
- recent action history;
- text controls extracted from the Android UI hierarchy, with bounds and centers.

Sensitive-click protection is enabled by default. If the model taps controls such as `赠送`, `充值`, `支付`, `付款`, `购买`, or `确认付款`, the environment blocks the action and stops recording. Use `--no-sensitive-click-guard` only when the risk is understood.

## Output Data

Without `--out`, each run creates a timestamped directory such as `work/20260908-160943-123456/`. With `--out`, the caller's directory is used. A run directory contains:

- `screenshots/step_000.png`: screenshot before the action, also the agent's current observation.
- `screenshots/step_000_post.png`: screenshot after the action completes.
- `videos/run.mp4`: continuous task video when scrcpy recording is enabled.
- `videos/step_000_CLICK.mp4`: step clips covering the action and post-evidence lifecycle.
- `trace.jsonl`: one JSON record per step.
- `summary.json`: termination reason, step count, completion flag, and startup details.

Each trace step stores paired screenshot paths and capture times in `screenshots.pre` / `screenshots.post`, and device action boundaries in `timing.action_started_at` / `timing.action_ended_at`. After an action, the environment waits 0.5 seconds by default before capturing the post screenshot, configurable with `--post-screenshot-wait`. Even if the action fails to parse, is blocked by the safety policy, or is `COMPLETE`, a post screenshot is still attempted whenever the pre screenshot succeeded.

These files are the direct input to the GraceBench evaluator.

## Single-App Boundary

With `--package`, the environment records the current foreground app. With `--strict-single-app`, the run aborts when the device leaves the target app. By default, leaving the app is recorded and execution continues.
