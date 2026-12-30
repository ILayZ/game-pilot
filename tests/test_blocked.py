"""Упёрлись в препятствие, которого на маршруте не было: счётчик места ушёл вперёд, а мы остались позади."""
import unittest
from types import SimpleNamespace

import numpy as np

from bot.route import MOTIONLESS, RECOVERY_STRONG, Fix, Follower, Node, parallax

GRAY = np.full((360, 576), 90, np.uint8)
RUN = frozenset({"w", "shift"})


def follower(known=None):
    route = SimpleNamespace(nodes=[Node(RUN, 0) for _ in range(60)], known_dodge=lambda _: known, now=(None, True))
    f = Follower(route, start=10)
    f.at = 0.0
    return f


class BlockedTest(unittest.TestCase):
    def wake(self, f, lost_at, found, now):
        """Потеряли дорогу на lost_at, поиск нашёл нас на found. Возвращает клавиши следующего такта."""
        f.place, f.search, f.look_at, f.back, f.left = float(lost_at), 1, now, 0.0, 0.0
        f.route.locate = lambda *_: Fix(found, RECOVERY_STRONG, 0, 1)
        f.step(GRAY, now)
        self.assertEqual((f.search, f.place), (0, found))
        return f.step(GRAY, now + .05).hold if now < f.dodge_until else frozenset()

    def test_second_return_to_the_same_place_goes_around(self):
        f = follower()
        self.assertFalse(self.wake(f, 30, 21, 10.))
        self.assertEqual(self.wake(f, 31, 22, 16.), {"a", "shift"})
        self.assertEqual(self.wake(f, 29, 20, 22.), {"a", "shift"})
        self.assertEqual(self.wake(f, 29, 20, 28.), {"d", "shift"})        # слева не вышло

    def test_known_side_is_used_at_once(self):
        self.assertEqual(self.wake(follower(known=1), 30, 21, 10.), {"d", "shift"})

    def test_progress_starts_over(self):
        f = follower()
        self.wake(f, 30, 21, 10.)
        self.assertFalse(self.wake(f, 50, 41, 20.))

    def test_ordinary_search_is_not_a_block(self):
        f = follower(known=1)
        for now, lost_at, found in ((10., 21, 21), (15., 21, 20), (20., 21, 24), (25., 50, 21)):
            self.assertFalse(self.wake(f, lost_at, found, now))


class StandingTest(unittest.TestCase):
    """Прогон 20261230_033635: бот стоял в гоночном автомате и немного поворачивался, а узлы шли."""
    focal = 288.

    def views(self, turn=0., ahead=0.):
        rng = np.random.default_rng(7)
        points = np.c_[rng.uniform(-4, 4, 80), rng.uniform(-1, 1.5, 80), rng.uniform(4, 14, 80)]
        a = np.radians(turn)
        moved = (points - [0, 0, ahead]) @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        return tuple(v[:, :2] / v[:, 2:] * self.focal + [288, 180] for v in (points, moved))

    def test_turning_on_the_spot_is_not_walking(self):
        for turn in (0, 5, -14, 30):
            self.assertLess(parallax(*self.views(turn), self.focal), .1)
        for turn in (0, 14):
            self.assertGreater(parallax(*self.views(turn, ahead=1.), self.focal), MOTIONLESS)

    def stuck(self, views, fix=None):
        f = follower()
        f.route.matcher = SimpleNamespace(pairs=lambda *_: views, focal=self.focal)
        f.place, f.fix = 30., fix
        return f, [f._stuck(t) for t in (1., 1.4, 1.9)][-1]

    def test_stuck_while_turning_steps_aside_and_takes_back_counted_nodes(self):
        f, stuck = self.stuck(self.views(14))
        self.assertTrue(stuck)
        self.assertAlmostEqual(f.place, 30 - .9 / .2)
        f, stuck = self.stuck(self.views(14), Fix(30, 40, 0, 1))
        self.assertTrue(stuck)
        self.assertEqual(f.place, 30)            # место узнано: счётчик ни при чём

    def test_walking_while_turning_is_not_stuck(self):
        f, stuck = self.stuck(self.views(14, ahead=1.))
        self.assertFalse(stuck)
        self.assertEqual(f.place, 30)


if __name__ == "__main__":
    unittest.main()
