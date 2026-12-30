import unittest
import numpy as np
import cv2
from bot.gp12_candidate import Candidate


class TestB(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.a, self.b = np.random.default_rng(42).integers(0, 256, (2,360,576), dtype=np.uint8)
        self.c = Candidate([self.a, self.b])

    def test_motion(self):
        for i in range(10):
            fix = self.c.step(np.roll(self.a, i*3, axis=1), i/30, [], [0,1])
            self.assertEqual(fix.node, 0)
            self.assertGreaterEqual(fix.points, 14)
            self.assertAlmostEqual(fix.scale, 1, delta=.04)
            self.assertAlmostEqual(fix.error, i*.5, delta=1.3)
            self.assertEqual(self.c.age, i%5)

    def test_cut(self):
        self.assertIsNotNone(self.c.step(self.a, 0, [], [0]))
        self.assertIsNone(self.c.step(self.b, .1, [], [0]))
        self.assertIsNone(self.c.step(self.b*0, .2, [], [1]))
        self.assertEqual(self.c.step(self.b, .3, [], [1]).node, 1)

    def test_mask(self):
        for i, stamp in enumerate([0, 0, 3]):
            fix = self.c.step(self.a, i, [(0,0,576,360,stamp)], [0])
            self.assertEqual(fix is None, i == 0)

    def test_invalid(self):
        for span in ([], [-1], [True], [2]):
            self.assertIsNone(self.c.step(self.a, 0, [], span))
        self.assertIsNotNone(self.c.step(self.a, 1, [], [0]))
        self.assertIsNone(self.c.step(self.a, .9, [], [0]))
        self.assertIsNone(self.c.step(self.a[:2], 2, [], [0]))
