import unittest
from unittest import mock

import numpy as np

from bot.route import Fix, Follower, Node, PROBE_TURN, RECOVERY_STRONG, SEARCH_SPAN
from tests.test_resume import route


def setUpModule():
    """Здесь проверяется один поиск с места, без переходов на новое (они в test_wander)."""
    limit = mock.patch("bot.route.WANDERS", 0)
    limit.start()
    unittest.addModuleCleanup(limit.stop)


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

    def test_strong_confirmation_moves_but_keeps_origin(self):
        self.f.route.matcher.pairs = lambda *_: None
        self.propose()
        deadline = self.f.ordinary.deadline
        self.locate.return_value = Fix(283, RECOVERY_STRONG, -PROBE_TURN, 1)
        self.f.step(self.b, .6)
        self.locate.return_value = None
        commands = [self.f.step(self.b, t) for t in (.8, 1., 1.2)]
        self.assertTrue(any("w" in c.hold for c in commands))
        self.assertGreater(self.f.place, 283)
        self.f.step(self.b, 2.4)
        self.assertEqual((self.f.search, self.f.place), (4, 273))
        self.assertEqual(self.f.ordinary.deadline, deadline)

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

    def test_motion_uses_normal_loss_threshold(self):
        for case in ("deadline", "budget", "dark", "black", "reach", "after", "dodge"):
            with self.subTest(case=case):
                self.setUp()
                f = self.f
                f.route.matcher.pairs = lambda *_: None
                if case == "budget":
                    f.search = 18
                self.propose()
                if case == "deadline":
                    f.ordinary.deadline = .8
                self.locate.return_value = Fix(283, 24, -PROBE_TURN, 1)
                f.step(self.b, .6)
                self.locate.return_value = None
                frame = self.b
                if case == "dark":
                    frame = np.zeros_like(self.b)
                elif case == "black":
                    f.route.now = (None, None)
                elif case == "reach":
                    f.route.nodes[283].tap = "e"
                    f.route.matcher.prompts = lambda _: True
                    f.route.matcher.prompted = lambda *_: False
                    f.route.matcher.compare = lambda *_: None
                elif case == "after":
                    f.route.nodes[283].after = 4
                elif case == "dodge":
                    f.dodge_until, f.dodge = 2.3, "a"
                for t in (1., 1.6, 2.2, 2.4):
                    f.step(frame, t)
                self.assertFalse(f.lost)
                self.assertGreaterEqual(f.place, 283)
                self.assertEqual(f.search, int(case in ("deadline", "budget")))
                if case == "dark":
                    f.step(frame, 7.2)
                    self.assertEqual((f.place, f.search), (273, 4))

    def test_strong_pair_keeps_full_retreat_and_original_corridor(self):
        for confirmed in (False, True):
            with self.subTest(confirmed=confirmed):
                self.setUp()
                f = self.f
                f.route.matcher.pairs = lambda *_: None
                self.propose()
                self.locate.return_value = Fix(283, 24, -PROBE_TURN, 1)
                f.step(self.b, .6)
                self.locate.return_value = Fix(284, 40, 0, 1) if confirmed else None
                for t in (.9, 1.2, 1.5):
                    f.step(self.a, t)
                before = f.place
                f.flee(1.5)
                commands = [f.step(np.roll(self.b, i * 7, axis=1), 1.5 + i * .1) for i in range(1, 45)]
                self.assertGreaterEqual(sum("w" in c.hold for c in commands), 38)
                self.assertLess(f.place, before - 15)
                self.assertLessEqual(f.recovery.low, 273)
