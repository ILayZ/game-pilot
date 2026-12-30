import unittest

import numpy as np

from bot.route import Fix, Follower, Node, PROBE_TURN, RECOVERY_STRONG, SEARCH_SPAN
from tests.test_resume import route


class SearchTest(unittest.TestCase):
    def setUp(self):
        r = route()
        r.nodes = [Node(frozenset({"w"}), 0) for _ in range(400)]
        r.drift = lambda _: None
        self.f = Follower(r, start=0)
        self.f.place, self.f.search = 273., 3
        self.locate = r.locate
        self.a, self.b = np.random.default_rng(42).integers(0, 255, (2, 72, 128), dtype=np.uint8)

    def propose(self):
        self.locate.return_value = Fix(283, 17, 0, 1)
        self.f.step(self.a, 0)
        self.assertEqual(self.f.place, 273)
        self.assertEqual(self.f.step(self.a, .2).turn, PROBE_TURN)

    def test_wrong_weak_match_keeps_original_region(self):
        self.propose()
        self.locate.return_value = None
        self.f.step(self.b, .6)
        self.assertEqual(self.f.search, 4)
        self.f.step(self.b, .8)
        self.f.step(self.b, 1.2)
        self.assertEqual(self.locate.call_args.args[1], 273)

    def test_second_look_turns_towards_the_taught_view(self):
        """Прогон 20261230_025128: дверь слева, взгляд вправо убирал её из кадра, и верный узел отвергался."""
        for error, turn in ((-11.3, -PROBE_TURN), (9.6, PROBE_TURN)):
            with self.subTest(error=error):
                self.setUp()
                self.f.route.known_dodge = lambda _: None
                self.locate.return_value = Fix(267, 18, error, 1)
                self.f.step(self.a, 0)
                self.assertEqual(self.f.step(self.a, .2).turn, turn)
                self.locate.return_value = Fix(266, 20, error - turn, 1)
                self.f.step(self.b, .6)
                self.assertEqual((self.f.place, self.f.search), (266, 0))

    def test_search_reaches_back_to_the_last_recognised_node(self):
        """Там же: узнали 70, упёрлись в косяк, насчитали 81. Настоящий узел 66 должен попасть в поиск."""
        self.f.place, self.f.known = 81., 70
        self.locate.return_value = None
        self.f.step(self.a, 0)
        _, place, behind, ahead = self.locate.call_args.args
        self.assertLessEqual(place - behind, 66)
        self.assertEqual(ahead, SEARCH_SPAN)

    def test_confirm_then_lose(self):
        self.propose()
        self.locate.return_value = Fix(283, 18, -PROBE_TURN, 1)
        self.f.step(self.b, .6)
        self.assertEqual(self.f.place, 283)
        self.assertFalse(self.f.search)
        self.locate.return_value = None
        self.f.step(self.b, 2.4)
        self.assertEqual((self.f.search, self.f.place), (4, 273))
        self.f.step(self.b, 31)
        self.assertTrue(self.f.lost)

    def test_strong_is_immediate_and_logged(self):
        self.locate.return_value = Fix(283, RECOVERY_STRONG, 0, 1.1)
        self.f.step(self.a, 0)
        self.assertFalse(self.f.search)
        self.assertEqual(self.f.search_events, [dict(node=283, points=24, scale=1.1, previous_place=273)])

    def test_strong_match_goes_on_from_memory(self):
        """Прогон 20261228_030708: узел 81 узнан по 99 точкам, дальше узнаваний нет. Стоять нельзя, надо идти."""
        self.f.route.matcher.pairs = lambda *_: None      # вид меняется: не упёрлись
        self.locate.return_value = Fix(283, 99, 0, 1)
        self.f.step(self.a, 0)
        self.locate.return_value = None
        commands = [self.f.step(self.b, .2 * i) for i in range(1, 7)]
        self.assertTrue(any("w" in c.hold for c in commands))
        self.assertGreater(self.f.place, 283)
        self.assertFalse(self.f.search)

    def test_pending_boundary(self):
        self.f.history.pending.add(278)
        self.locate.return_value = Fix(283, 40, 0, 1)
        self.f.step(self.a, 0)
        self.assertEqual(self.f.place, 273)
        self.assertEqual(self.f.history.pending, {278})

    def test_interrupt(self):
        for hide in (True, False):
            self.f = Follower(self.f.route, start=0)
            self.f.place, self.f.search = 273., 3
            self.propose()
            if hide:
                self.f.suspend_for_hide()
            else:
                self.f.flee(.3)
            self.assertIsNone(self.f.ordinary)

    def test_move_then_stop(self):
        self.f.search = 9
        self.f.step(self.a, 0)
        self.assertIn("w", self.f.step(self.a, .3).hold)
        self.assertFalse(self.f.step(self.a, 31).hold)
        self.assertTrue(self.f.lost)

    def test_frozen_frame_rejects_even_consistent_angles(self):
        self.propose()
        self.locate.return_value = Fix(283, 17, -PROBE_TURN, 1)
        self.f.step(self.a, .6)
        self.assertEqual(self.f.place, 273)
        self.assertEqual(self.f.search, 4)
        self.assertFalse(self.f.search_events)
