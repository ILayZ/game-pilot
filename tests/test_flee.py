import unittest
from types import SimpleNamespace

import numpy as np

from bot.route import CALM, FLEE, Follower, Node

GRAY = np.full((360, 576), 50, np.uint8)
RUN = frozenset({"w", "shift"})


def follower(place=20, headings=None, start=0):
    nodes = [Node(RUN, h) for h in (headings or [0] * 40)]
    f = Follower(SimpleNamespace(nodes=nodes), start=start)
    f.place, f.heading, f.at = float(place), float(nodes[place].heading), 0.0
    return f


def play(f, seconds, now=0.0):
    out = []
    while now < seconds:
        now += .05
        out.append(f.step(GRAY, now) if f.fleeing else None)
    return out


class FleeTest(unittest.TestCase):
    def test_turns_round_then_runs_back(self):
        f = follower()
        self.assertTrue(f.flee(0.0))
        commands = play(f, FLEE - .1)
        self.assertEqual(commands[0].hold, frozenset())
        self.assertEqual(commands[-1].hold, RUN)
        self.assertAlmostEqual(abs(sum(c.turn for c in commands)), 180, delta=1)
        self.assertLess(f.place, 5)

    def test_faces_the_enemy_while_waiting_then_searches(self):
        f = follower()
        f.flee(0.0)
        commands = play(f, FLEE + CALM - .2)
        self.assertEqual(commands[-1].hold, frozenset())
        self.assertAlmostEqual(f.heading % 360, 0, delta=1)
        f.step(GRAY, FLEE + CALM + .1)
        self.assertFalse(f.fleeing)
        self.assertTrue(f.search)

    def test_never_behind_the_start(self):
        f = follower(place=12, start=10)
        f.flee(0.0)
        play(f, FLEE)
        self.assertEqual(f.place, 10)

    def test_can_run_again_while_waiting_but_not_while_running(self):
        f = follower()
        f.flee(0.0)
        self.assertFalse(f.flee(1.0))
        self.assertTrue(f.flee(FLEE + 1))


if __name__ == "__main__":
    unittest.main()
