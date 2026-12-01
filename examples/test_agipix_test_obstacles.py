"""AGIPIX_TEST_BOXES parsing (no Isaac)."""
import unittest

from agipix_test_obstacles import boxes_from_env, parse_boxes


class TestBoxesTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_boxes("0.8,-0.6,1.8,0.6,0.5; 3,3,4,4,1"),
                         [(0.8, -0.6, 1.8, 0.6, 0.5), (3.0, 3.0, 4.0, 4.0, 1.0)])

    def test_default_off(self):
        self.assertEqual(boxes_from_env({}), [])
        self.assertEqual(boxes_from_env({"AGIPIX_TEST_BOXES": ""}), [])

    def test_rejects_bad_boxes(self):
        for text in ("1,2,3,4", "1,0,0,1,1", "0,0,1,1,0"):
            with self.assertRaises(ValueError):
                parse_boxes(text)


if __name__ == "__main__":
    unittest.main()
