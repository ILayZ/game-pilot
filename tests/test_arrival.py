import unittest
from unittest import mock

import numpy as np

from bot.route import Fix, Follower, Node
from tests.benchmark_recorder import session_for


def setUpModule():
    """Здесь проверяется один поиск с места, без переходов на новое (они в test_wander)."""
    limit = mock.patch("bot.route.WANDERS", 0)
    limit.start()
    unittest.addModuleCleanup(limit.stop)


class ArrivalTest(unittest.TestCase):
    def setUp(self):
        self.s = session_for(None)
        self.addCleanup(self.s.close)
        route = self.s.follower.route
        route.nodes = [Node(frozenset({"w"}), 0) for _ in range(134)]
        self.match = Fix(133, 31, 0, 1)
        route.locate = lambda *_: self.match
        self.s.follower = self.f = Follower(route, start=0)
        self.f.place, self.f.search = 118.9, 1
        self.gray = np.full((36, 58), 80, np.uint8)

    def test_one_match_after_search_is_not_arrival(self):
        self.f.step(self.gray, 80.6)
        self.match = None
        self.f.step(self.gray, 80.7)
        self.assertFalse(self.f.done)
        for i in range(1, 200):
            self.f.step(self.gray, 80.7 + .2*i)
            if self.f.lost:
                break
        self.assertTrue(self.f.lost)
        self.assertFalse(self.f.done)

    def test_repeated_frozen_view_is_bounded(self):
        for i in range(200):
            self.f.step(self.gray, .2*i)
            if self.f.lost or self.f.done:
                break
        self.assertTrue(self.f.lost)

    def test_second_view_confirms_and_logs_unresolved(self):
        events = {}
        self.s._log = lambda kind, **kw: events.update({kind: kw})
        self.f.history.pending.add(36)
        self.match = Fix(133, 31, 6, 1)
        self.f.step(self.gray, 0)
        self.assertTrue(self.f.step(self.gray, .2).turn)
        self.match = Fix(133, 28, 0, 1)
        self.f.step(self.gray, .6)
        self.match = None
        self.s._follow(self.s.window.grab(), .8)
        end = events["route_end"]
        self.assertEqual((end["node"], end["points"]), (133, 28))
        self.assertEqual(end["unresolved"], [36])
        self.assertFalse(end["done"])

    def test_one_wrong_match_shortly_before_the_end(self):
        """Ошиблись за несколько узлов до финиша: дойти до него по памяти тоже нельзя."""
        for node in range(120, 134):
            with self.subTest(node=node):
                self.f = Follower(self.s.follower.route, start=0)
                self.f.place, self.f.search = 118.9, 1
                self.match = Fix(node, 31, 0, 1)
                self.f.step(self.gray, 0.)
                self.match = None
                for i in range(1, 200):
                    self.f.step(self.gray, .2*i)
                    if self.f.done or self.f.lost:
                        break
                self.assertFalse(self.f.done)

    def test_second_view_may_match_the_next_node(self):
        """На настоящих кадрах после поворота на 6° в 3 случаях из 42 узнаётся соседний узел."""
        self.match = Fix(130, 31, 6, 1)
        self.f.step(self.gray, 0)
        self.f.step(self.gray, .2)
        self.match = Fix(131, 28, 0, 1)
        self.f.step(self.gray, .6)
        self.assertEqual(self.f.search, 0)
        self.assertEqual(self.f.place, 131)

    def test_sparse_walk_to_end(self):
        self.f.search, self.f.place = 0, 129.
        self.match = Fix(129, 25, 0, 1)
        self.f.step(self.gray, 0)
        self.match = None
        for i in range(1, 6):
            self.f.step(self.gray, .2*i)
            if self.f.done:
                break
        self.assertTrue(self.f.done)
        self.assertEqual(self.f.arrival.node, 129)

    def test_initial_match_is_provisional(self):
        f = Follower(self.f.route, initial_fix=self.match)
        self.assertTrue(f.search)
        self.assertFalse(f.done)
        self.assertNotEqual(f.place, 133)

    def test_recovery_does_not_commit_a_single_match(self):
        from bot.route import Recovery
        self.f.recovery = recovery = Recovery(119)
        recovery.deadline = 1.
        recovery.scan = lambda *_: (True, self.match)
        self.f.step(self.gray, 0)
        self.assertIs(self.f.recovery, recovery)
        self.assertEqual(self.f.place, 118.9)
        self.f.step(self.gray, 1.)
        self.assertTrue(self.f.lost)
        self.assertFalse(self.f.done)
