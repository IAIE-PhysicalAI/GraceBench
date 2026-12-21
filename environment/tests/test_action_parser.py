from __future__ import annotations

import unittest

from probench_env.action import ActionParseError, ActionType, parse_action


class ActionParserTest(unittest.TestCase):
    def test_parse_click_json(self) -> None:
        action = parse_action(
            {
                "action": "CLICK",
                "coordinate_space": "pixel",
                "x": 540,
                "y": 480,
            }
        )
        self.assertEqual(action.type, ActionType.CLICK)
        self.assertEqual(action.coordinate_space, "pixel")
        self.assertEqual(action.x, 540)
        self.assertEqual(action.y, 480)

    def test_parse_aitw_touch_point_as_yx(self) -> None:
        action = parse_action(
            {
                "action_type": "click",
                "coordinate_space": "pixel",
                "touch_point": [750, 250],
            }
        )
        self.assertEqual(action.type, ActionType.CLICK)
        self.assertEqual(action.x, 250)
        self.assertEqual(action.y, 750)

    def test_parse_swipe_text(self) -> None:
        action = parse_action("SWIPE(540, 1800, 540, 400, 750)")
        self.assertEqual(action.type, ActionType.SWIPE)
        self.assertEqual(action.coordinate_space, "pixel")
        self.assertEqual(action.duration_ms, 750)

    def test_rejects_non_pixel_coordinate_space(self) -> None:
        with self.assertRaisesRegex(ActionParseError, "expected 'pixel'"):
            parse_action(
                {
                    "action": "CLICK",
                    "coordinate_space": "normalized",
                    "x": 0.5,
                    "y": 0.25,
                }
            )

    def test_click_json_requires_coordinate_space(self) -> None:
        with self.assertRaisesRegex(ActionParseError, "Missing coordinate_space"):
            parse_action({"action": "CLICK", "x": 540, "y": 480})

    def test_rejects_fractional_pixel_coordinates(self) -> None:
        with self.assertRaisesRegex(ActionParseError, "integer pixel"):
            parse_action(
                {
                    "action": "CLICK",
                    "coordinate_space": "pixel",
                    "x": 0.182,
                    "y": 0.162,
                }
            )

    def test_parse_type_with_spaces(self) -> None:
        action = parse_action('TYPE "hello world"')
        self.assertEqual(action.type, ActionType.TYPE)
        self.assertEqual(action.text, "hello world")

    def test_home_is_rejected(self) -> None:
        with self.assertRaises(ActionParseError):
            parse_action("HOME")


if __name__ == "__main__":
    unittest.main()
