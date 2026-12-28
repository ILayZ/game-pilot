"""Возобновление маршрута без игры и записей."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from bot.route import Follower, Node

GRAY = np.full((36, 58), 80, np.uint8)


def route():
    return SimpleNamespace(
        nodes=[Node(frozenset({"w"}), 0, "e" if i in (5, 35) else None) for i in range(40)],
        now=(None, True), locate=Mock(return_value=None),
        matcher=SimpleNamespace(prompts=lambda _: False))


class ResumeTest(unittest.TestCase):
    def test_mid_route_join(self):
        f = Follower(route(), start=30)
        self.assertNotIn("e", f.step(GRAY, 0).hold)
        self.assertEqual(f.place, 30)
        self.assertEqual(f.next_tap(), 35)
        self.assertEqual(f.history.skipped, {5})
        self.assertFalse(f.history.confirmed)
        f.place = 35
        self.assertIn("e", f.step(GRAY, .1).hold)

    def test_search_does_not_confirm_a_skipped_key(self):
        r = route()
        f = Follower(r)
        r.locate.return_value = SimpleNamespace(node=25, error=0)
        f.step(GRAY, 0)
        self.assertEqual(f.next_tap(), 35)
        self.assertEqual(f.history.skipped, {5})
        self.assertFalse(f.history.confirmed)
        self.assertFalse(f.history.held)
        f.search = 1
        r.locate.return_value = SimpleNamespace(node=4, error=0)
        f.step(GRAY, .1)
        self.assertEqual(f.next_tap(), 5)

    def test_interruption_and_return_to_same_key(self):
        r = route()
        f = Follower(r, {"e": .4}, start=5)
        self.assertIn("e", f.step(GRAY, 0).hold)
        later = Follower(r, start=30, history=f.history)
        self.assertEqual(later.history.pending, {5})
        self.assertEqual(later.next_tap(), 35)
        retry = Follower(r, start=5, history=later.history)
        self.assertIn("e", retry.step(GRAY, 1).hold)
        retry.step(GRAY, 1.5)
        self.assertFalse(retry.history.pending)
        self.assertEqual(retry.history.held, {5})
        self.assertFalse(retry.history.confirmed)
        self.assertEqual(Follower(r, start=5, history=retry.history).next_tap(), 35)

    def test_new_attempt_or_different_route_drops_progress(self):
        r = route()
        f = Follower(r, start=0)
        self.assertEqual(f.next_tap(), 5)
        f.history.confirmed.add(5)
        self.assertEqual(Follower(r, start=0, history=f.history).next_tap(), 35)
        self.assertEqual(Follower(r, start=0).next_tap(), 5)
        self.assertEqual(Follower(route(), start=0, history=f.history).next_tap(), 5)

    def test_blind_press_is_repeated_when_the_hint_appears_after_search(self):
        r = route()
        r.matcher.prompted = lambda *_: True
        r.drift = lambda _: None
        f = Follower(r, {"e": .1}, start=5)
        f._press(5, 0)
        f._finish_hold(.2)
        f.blind_tap, f.search = 5, 1
        r.locate.return_value = SimpleNamespace(node=4, error=0)
        f.step(GRAY, .3)
        r.locate.return_value = None
        self.assertIn("e", f.step(GRAY, .35).hold)

    def test_interrupted_repeat_is_still_the_next_key(self):
        f = Follower(route(), {"e": .4}, start=5)
        f._press(5, 0)
        f._finish_hold(.5)
        f._press(5, 1)
        self.assertTrue(f.flee(1.1))
        self.assertEqual(f.next_tap(), 5)
