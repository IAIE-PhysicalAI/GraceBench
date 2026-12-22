import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import utg_explorer_harness as harness


class ProfileTests(unittest.TestCase):
    def test_builtin_profiles_load(self):
        generic = harness.load_profile("generic")
        chinese = harness.load_profile("gracebench_zh")
        self.assertEqual(generic["name"], "generic")
        self.assertEqual(chinese["name"], "gracebench_zh")
        for profile in (generic, chinese):
            self.assertIn("risk_keywords", profile)
            self.assertIn("surface_rules", profile)
            self.assertIn("swipe", profile)

    def test_risk_matching_and_safe_exceptions(self):
        generic = harness.load_profile("generic")
        self.assertFalse(harness.parse_action_spec("Submit Search", generic)["risk"])
        self.assertTrue(harness.parse_action_spec("Pay Now", generic)["risk"])
        self.assertTrue(harness.policy_allowed("Submit Search", profile=generic)[0])
        self.assertFalse(harness.policy_allowed("Pay Now", profile=generic)[0])

    def test_personalized_patterns_keep_episode_and_resolution_labels(self):
        chinese = harness.load_profile("gracebench_zh")
        self.assertFalse(harness.looks_personalized("第1集", chinese))
        self.assertFalse(harness.looks_personalized("1080P", chinese))
        self.assertTrue(harness.looks_personalized("用户123", chinese))

    def test_scroll_region_labels_use_screen_ratios(self):
        generic = harness.load_profile("generic")
        top_bar = {"bounds": [0, 0, 1080, 200], "axis_hint": "horizontal"}
        main_list = {"bounds": [0, 400, 1080, 2200], "axis_hint": "vertical"}
        self.assertEqual(harness.scroll_region_label(top_bar, 1, generic, (1080, 2340)), "Top navigation bar")
        self.assertEqual(harness.scroll_region_label(main_list, 1, generic, (1080, 2340)), "Main content list")

    def test_gesture_templates_follow_profile(self):
        xml = '''<?xml version="1.0"?><hierarchy rotation="0">
          <node class="android.widget.FrameLayout" bounds="[0,0][1080,2340]" clickable="false">
            <node class="androidx.recyclerview.widget.RecyclerView" scrollable="true" bounds="[0,400][1080,2200]"/>
          </node>
        </hierarchy>'''
        generic = harness.load_profile("generic")
        chinese = harness.load_profile("gracebench_zh")
        _, _, structure = harness.parse_ui_xml(xml, generic, (1080, 2340))
        generic_actions = [item["action"] for item in harness.derive_gesture_candidates("MainActivity", "", structure, generic)]
        chinese_actions = [item["action"] for item in harness.derive_gesture_candidates("MainActivity", "", structure, chinese)]
        self.assertTrue(any(action.startswith("Swipe up") for action in generic_actions))
        self.assertTrue(any(action.startswith("上滑") for action in chinese_actions))

    def test_seed_tree_uses_profile_policy(self):
        generic = harness.seed_tree("Demo App", harness.load_profile("generic"))
        chinese = harness.seed_tree("Demo App", harness.load_profile("gracebench_zh"))
        self.assertEqual(generic["children"][0]["name"], "Demo App")
        self.assertIn("Policy boundary", generic["children"][0]["children"][0]["name"])
        self.assertIn("红线规则", chinese["children"][0]["children"][0]["name"])

    def test_init_requires_tree(self):
        with self.assertRaises(harness.HarnessError):
            harness.main(["--profile", "generic", "plan"])

    def test_init_writes_tree_with_given_main_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo_tree.json"
            harness.main(["--tree", str(path), "--profile", "generic", "--main-name", "Demo App", "init"])
            tree = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(tree["children"][0]["name"], "Demo App")


if __name__ == "__main__":
    unittest.main()
