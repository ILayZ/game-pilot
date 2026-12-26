"""Проверки всей цепочки от готовой детекции до ввода без игры."""
import unittest
from dataclasses import replace

from tests.encounters import CASES, Frame, compare, replay, report


class EncounterTest(unittest.TestCase):
    def test_scenarios(self):
        for name, frames in CASES.items():
            with self.subTest(case=name):
                trace = replay(frames)
                compare(trace, replay(frames))
                self.assertEqual(len(trace), len(frames))
                for i, (frame, tick) in enumerate(zip(frames, trace)):
                    where = f"{name}, tick {i}, {frame.ms} ms"
                    self.assertEqual(tick.mode, frame.mode, where)
                    self.assertEqual(tick.keys, frame.keys, where)
                stats = report(frames, trace)
                self.assertEqual((stats.missed, stats.false_escapes), (0, 0))

    def test_approach_times(self):
        frames = CASES["chica"]
        stats = report(frames, replay(frames))
        self.assertEqual((stats.detected, stats.accepted, stats.moved), (0, 200, 200))

    def test_first_difference(self):
        trace = replay(CASES["monty"])
        changed = [trace[0], replace(trace[1], dx=999), replace(trace[2], keys="")]
        with self.assertRaisesRegex(AssertionError, "tick 1"):
            compare(trace, changed)

    def test_counts_are_independent_of_policy(self):
        # Одна угроза без распознавания и один ложный старт на двух тактах.
        quiet = [Frame(0), Frame(50)]
        alert = CASES["occlusion"][:2]
        self.assertEqual(report(alert, replay(quiet)).missed, 1)
        self.assertEqual(report(quiet, replay(alert)).false_escapes, 1)

    def test_outage_and_focus_loss(self):
        self.assertIsNone(report(CASES["outage"], replay(CASES["outage"])).detected)
        trace = replay(CASES["outage"])
        self.assertIn("eyes_error", trace[1].events)
        self.assertNotIn("eyes_error", trace[2].events)
        stopped = replay(CASES["focus"])[-1]
        self.assertFalse(stopped.keys)
        self.assertEqual(stopped.dx, 0)
