# UTG Explorer

`utg_explorer_harness.py` is the mechanical outer loop used to build and maintain application UTGs on a connected Android device. It observes the current screen, extracts UI hierarchy candidates, attaches analyzed states and actions to a tree, surfaces pending high-value actions, and executes policy-approved taps, swipes, back navigation, and text input.

Semantic decisions remain explicit through command arguments, so the harness can be reused across applications without hard-coded app paths.

```bash
python3 explorer/utg_explorer_harness.py \
  --tree data/ui_trees/hongguo_ui_tree.json \
  --evidence-dir artifacts/hongguo_manual_session \
  observe --label "current page" --wait 2
```

Run from the repository root. Without `--serial`, the harness selects the only connected device. Available commands: `observe`, `attach`, `plan`, `reconcile`, `tap`, `swipe`, `back`, `input-text`, `write-policy`, and `init`.

The full working method, safety rules, and quality checklist are in [utg_exploration.md](utg_exploration.md).
