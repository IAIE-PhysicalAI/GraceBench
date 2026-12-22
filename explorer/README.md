# UTG Explorer

`utg_explorer_harness.py` is the mechanical outer loop used to build and maintain application UTGs on a connected Android device. It observes the current screen, extracts UI hierarchy candidates, attaches analyzed states and actions to a tree, surfaces pending high-value actions, and executes policy-approved taps, swipes, back navigation, and text input.

The harness is application-agnostic. UI vocabulary, risk keywords, surface types, swipe settings, and scroll-region thresholds come from a JSON profile under `explorer/profiles/`. The default `generic` profile is language-neutral. `gracebench_zh` preserves the Chinese exploration vocabulary used by GraceBench.

## Usage

```bash
python3 explorer/utg_explorer_harness.py \
  --tree data/ui_trees/example_ui_tree.json \
  --evidence-dir artifacts/example_session \
  --profile generic \
  --main-name "Example App UTG" \
  observe --label "current page" --wait 2
```

`--tree` is required for `attach`, `plan`, `reconcile`, and `init`. `--main-name` defaults to the existing main node in the tree, or to the tree filename stem for `init`. `--profile` accepts a profile name or a JSON file path. Use `--package` to verify the foreground package during `observe`, `--screen-size WxH` to override device size detection, and `--remote-xml-path` to change the device-side XML dump path.

For GraceBench exploration, select the Chinese profile explicitly:

```bash
python3 explorer/utg_explorer_harness.py \
  --tree data/ui_trees/hongguo_ui_tree.json \
  --evidence-dir artifacts/hongguo_manual_session \
  --profile gracebench_zh \
  --main-name "红果短剧核心交互链路图" \
  plan --limit 20
```

Without `--serial`, the harness selects the only connected device. Available commands: `observe`, `attach`, `plan`, `reconcile`, `tap`, `swipe`, `back`, `input-text`, `write-policy`, and `init`.

The full working method, safety rules, and quality checklist are in [utg_exploration.md](utg_exploration.md).
