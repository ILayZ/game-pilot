"""Проскочили крутой поворот: бот должен отойти назад, и чем дальше проскочил, тем дольше (не больше предела)."""
import unittest
from types import SimpleNamespace as NS

from bot.route import Follower


def follower(headings, hold=frozenset({"w", "shift"})):
    nodes = [NS(heading=h, hold=hold, dark=False, tap=None) for h in headings]
    return Follower(NS(nodes=nodes), start=0)


class OvershootTest(unittest.TestCase):
    HEADINGS = [0, 0, 0, 0, 90, 90, 90]          # поворот на узле 4

    def test_passed_turn(self):
        f = follower(self.HEADINGS)
        self.assertEqual(f._passed(NS(node=3, scale=1.39)), 4)
        self.assertGreater(f.excess, 0.3)

    def test_right_place_or_short(self):
        f = follower(self.HEADINGS)
        for node, scale in (3, 1.0), (3, 0.8), (2, 1.06):       # узлом раньше вид и должен быть крупнее
            self.assertIsNone(f._passed(NS(node=node, scale=scale)))

    def test_far_from_turn_or_gentle(self):
        self.assertIsNone(follower(self.HEADINGS)._passed(NS(node=0, scale=1.39)))
        self.assertIsNone(follower([0, 0, 0, 0, 10, 10])._passed(NS(node=3, scale=1.39)))

    def test_only_once_per_turn(self):
        f = follower(self.HEADINGS)
        f.over_node = 4
        self.assertIsNone(f._passed(NS(node=3, scale=1.39)))


if __name__ == "__main__":
    unittest.main()
