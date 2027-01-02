import unittest

import cv2
import numpy as np

import preflight
from bot.route import Matcher, small
from tests.test_route import view


def screen(heading):
    return cv2.cvtColor(cv2.resize(view(heading), preflight.SIZE), cv2.COLOR_GRAY2BGR)


class Preflight(unittest.TestCase):
    def test_good_frame_has_no_problems(self):
        self.assertEqual(preflight.check_frame(screen(0)), [])

    def test_wrong_size_and_black_screen_are_reported(self):
        self.assertIn("1280x800", preflight.check_frame(np.full((800, 1280, 3), 90, np.uint8))[0])
        self.assertIn("чёрный", preflight.check_frame(np.zeros((720, 1152, 3), np.uint8))[0])

    def test_start_is_recognised_only_at_the_start(self):
        nodes, matcher = [small(screen(6 * i)) for i in range(3)], Matcher()
        self.assertEqual(preflight.check_start(screen(6), matcher, nodes)[0], 1)
        self.assertIsNone(preflight.check_start(screen(180), matcher, nodes))

    def test_measure_reports_p95(self):
        ticks = iter(np.arange(0, 100, .1))
        self.assertAlmostEqual(preflight.measure(lambda: 1, lambda frame: None, times=5, clock=lambda: next(ticks)), .1)


if __name__ == "__main__":
    unittest.main()
