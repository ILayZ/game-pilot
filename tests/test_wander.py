"""Дорогу с места не узнать: бот не сдаётся, а переходит туда, где вид открытее, и ищет оттуда (31.12.2026)."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from bot.route import SEARCH_SPAN, WANDER_RUN, WANDERS, Fix, Follower, Node

RUN = frozenset({"w", "shift"})
STEP_TIME = .1


def view(heading, moving):
    """У стены вид ровный, в сторону 120 градусов открытый. На ходу картинка меняется."""
    image = np.full((360, 576), 90, np.uint8)
    if abs((heading - 120 + 180) % 360 - 180) < 30:
        image[::, ::] = np.tile(np.repeat(np.arange(0, 240, 20, np.uint8), 48), (360, 1))
        image[::90] = 0
        image = np.roll(image, 40 * (moving % 12), axis=1)
    return image


class World:
    """Дорогу узнаём, только когда отошли от стены на seconds секунд."""

    def __init__(self, seconds, node=20, taps=(), frozen=False):
        nodes = [Node(RUN, 0., "e" if i in taps else None) for i in range(120)]
        self.walked, self.need, self.node, self.frozen = 0., seconds, node, frozen
        route = SimpleNamespace(nodes=nodes, now=(None, True), match=self.match, drift=lambda _: None, known_dodge=lambda _: None,
                                locate=lambda _, at, behind=3, ahead=7: self.match(None, range(max(0, int(at) - behind), min(len(nodes), int(at) + ahead + 1))),
                                matcher=SimpleNamespace(pairs=lambda *_: None, prompted=lambda *_: False, prompts=lambda *_: False,
                                                        features=lambda _: (None, True)))
        self.f = Follower(route, start=20)
        self.now, self.keys = 10., []

    def match(self, now, span):
        if self.walked >= self.need and self.node in span and abs((self.f.heading + 180) % 360 - 180) < 45:
            return Fix(self.node, 60, 0., 1.)
        return None

    def run(self, limit, until=lambda f: f.lost):
        end = self.now + limit
        while self.now < end and not until(self.f):
            command = self.f.step(view(self.f.heading, 0 if self.frozen else int(self.walked * 10)), self.now)
            self.keys.append((self.f.wanders, command.hold))
            if self.f.wanders and "w" in command.hold:
                self.walked += STEP_TIME
            self.now += STEP_TIME
        return self.f


class WanderTest(unittest.TestCase):
    def test_finds_the_road_from_a_new_place(self):
        f = World(WANDER_RUN * .8).run(90, lambda f: f.lost or f.wanders and not f.search)
        self.assertFalse(f.lost)
        self.assertEqual(f.wanders, 1)
        self.assertAlmostEqual(f.place, 20, delta=1)
        self.assertIsNone(f.recovery)

    def test_old_behaviour_gives_up(self):
        with patch("bot.route.WANDERS", 0):
            f = World(WANDER_RUN * .8).run(90)
        self.assertTrue(f.lost)
        self.assertEqual(f.wander_events, [])

    def test_number_of_walks_is_limited(self):
        world = World(1e9)
        f = world.run(400)
        self.assertTrue(f.lost)
        self.assertEqual(len(f.wander_events), WANDERS)
        self.assertLess(world.now, 200)

    def test_walks_towards_the_open_view(self):
        f = World(1e9).run(60, lambda f: f.wanders)
        self.assertLess(abs((f.wander_events[0]["heading"] - 120 + 180) % 360 - 180), 40)

    def test_searches_wider_but_not_past_an_unpressed_button(self):
        far = 20 + SEARCH_SPAN + 25
        f = World(1., node=far).run(90, lambda f: f.lost or f.wanders and not f.search)
        self.assertFalse(f.lost)
        self.assertAlmostEqual(f.place, far, delta=1)
        f = World(1., node=far, taps=(30,)).run(400)
        self.assertTrue(f.lost)

    def test_goes_round_an_obstacle(self):
        world = World(1e9, frozen=True)
        world.run(60, lambda f: f.wanders > 1)
        self.assertTrue(any(n == 1 and hold & {"a", "d"} for n, hold in world.keys))

    def test_nobody_is_chasing_during_the_walk(self):
        f = World(1e9).run(60, lambda f: f.wanders)
        self.assertTrue(f.recovery.wide)
        f.flee(100.)
        self.assertFalse(f.recovery.wide)


if __name__ == "__main__":
    unittest.main()
