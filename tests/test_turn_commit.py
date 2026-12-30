"""Крутой поворот: пришли почти к месту и поворачиваем, а не топчемся (узел 160, прогон 20261230_040747)."""
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from bot.route import Fix, Follower, Node

GRAY = np.full((360, 576), 90, np.uint8)
RUN = frozenset({"w", "shift"})
TURN = 20           # первый узел после поворота


def follower(scale, node=TURN - 1, after=(), smooth=True):
    nodes = [Node(RUN if i != TURN else frozenset(), -126. if i < TURN else -71.) for i in range(40)]
    for i, change in after:
        nodes[i] = change(nodes[i])
    seen = SimpleNamespace(scale=scale)

    def locate(_, place, behind=3, ahead=7):
        # Пока смотрим вдоль старого коридора, виден последний узел перед поворотом.
        if abs(f.heading + 126) < 15 and place - behind <= node:
            return Fix(node, 50, 0., seen.scale)
        return None
    route = SimpleNamespace(nodes=nodes, now=(None, True), locate=locate, drift=lambda _: None,
                            known_dodge=lambda _: None,
                            matcher=SimpleNamespace(pairs=lambda *_: None, prompted=lambda *_: False,
                                                    prompts=lambda *_: False))
    f = Follower(route, start=0, smooth=smooth)
    f.place, f.heading, f.best = TURN - .4, -126., TURN - .4       # счётчик пришёл к повороту раньше ног
    return f, seen


def turned_at(f, limit=4.):
    """Секунды до начала поворота."""
    t = 0.
    while t < limit:
        f.step(GRAY, 10 + t)
        if f.heading > -120:
            return t
        t += .1
    return limit


class TurnCommitTest(unittest.TestCase):
    def test_almost_there_turns_at_once(self):
        """Раньше 3,4 с при любом масштабе меньше 0,98, и в тесте, и в игре."""
        for scale in (.89, .94, .97):
            with self.subTest(scale=scale):
                self.assertLess(turned_at(follower(scale)[0]), 1.)

    def test_recognised_by_an_earlier_node(self):
        self.assertLess(turned_at(follower(1.1, TURN - 3)[0]), 1.)

    def test_farther_view_walks_longer_before_turning(self):
        self.assertGreater(turned_at(follower(.75)[0]), turned_at(follower(.94)[0]) + .4)

    def test_still_two_nodes_away_is_not_the_corner(self):
        f, _ = follower(1., TURN - 3)
        f.place = float(TURN - 3)
        f.step(GRAY, 10.)
        f.step(GRAY, 10.1)
        self.assertEqual(f.floor, 0)

    def test_corner_before_a_press_or_a_taught_wait_is_left_as_it_was(self):
        for change in (dict(tap="e"), dict(after=5.)):
            with self.subTest(change=change):
                f, _ = follower(.94, after=[(TURN + 1, lambda n: replace(n, **change))])
                f.place = float(TURN)
                self.assertIsNone(f._at_corner(Fix(TURN - 1, 50, 0., .94), 10.))
                self.assertIsNone(f._at_corner(Fix(TURN - 1, 50, 0., .94), 12.))


if __name__ == "__main__":
    unittest.main()
