import unittest
from dataclasses import replace
from types import SimpleNamespace

from gp42_replay import Receipt, Tick, replay


class ReplayTest(unittest.TestCase):
    def test_external_events(self):
        from gp42_replay import Flee, TurnResult
        from bot.route import Follower, Node
        route = SimpleNamespace(nodes=[Node(frozenset(), 0.) for _ in range(50)])
        meta = replace(self.meta, count=3, start=0)
        def fresh(m):
            return Follower(route, start=m.start, smooth=True)
        original = fresh(meta)
        original.flee(9.9, -1.)
        first = original.step([120], 9.95, .12)
        a = original.step([120], 10., .12)
        segments = ((10.01, a.turn * .9),)
        original.reconcile_turn(a, segments, True)
        b = original.step([120], 10.1, .12)
        ticks = [Tick(0, 9.95, .12, [120], first, (Flee(9.9, -1.),)),
                 Tick(1, 10., .12, [120], a, after=(TurnResult(10.02, segments, True),)),
                 Tick(2, 10.1, .12, [120], b)]
        controller = fresh(meta)
        self.assertIsNone(replay(meta, ticks, lambda _: controller).first_difference)
        self.assertEqual(controller.heading, original.heading)
        self.assertNotEqual(a.turn, 0)
        with self.assertRaises(ValueError):
            replay(meta, [*ticks[:2], replace(ticks[2], before=(Flee(9.),))], self.fresh)

    def setUp(self):
        self.meta = Receipt("a" * 40, "route-v1", ("smooth",), 3)
        self.ticks = [Tick(i, 10 + i * .1, .12, i, i) for i in range(3)]
        self.calls = []

    def fresh(self, meta):
        self.assertEqual(meta, self.meta)

        def step(gray, now, delay):
            self.calls.append((gray, now, delay))
            return gray

        return SimpleNamespace(step=step)

    def test_stop_at_first_difference(self):
        self.ticks[1] = replace(self.ticks[1], expected=8)
        result = replay(self.meta, self.ticks, self.fresh)
        self.assertEqual(result.first_difference, 1)
        self.assertEqual(result.commands, (0, 1))
        self.assertEqual(len(self.calls), 2)

    def test_repeat_with_recorded_clock(self):
        for _ in range(2):
            result = replay(self.meta, iter(self.ticks), self.fresh)
            self.assertIsNone(result.first_difference)
            self.assertEqual(result.commands, (0, 1, 2))
        self.assertEqual(self.calls, [(i, 10+i*.1, .12) for i in range(3)] * 2)

    def test_invalid_trace_never_steps(self):
        for ticks in (self.ticks[:-1], self.ticks[::-1],
                      [self.ticks[0], replace(self.ticks[1], now=9), self.ticks[2]],
                      [replace(self.ticks[0], delay=float("nan")), *self.ticks[1:]],
                      [replace(self.ticks[0], observation=None), *self.ticks[1:]]):
            with self.assertRaises(ValueError):
                replay(self.meta, ticks, self.fresh)
        self.assertFalse(self.calls)

    def test_alarm_hide_rejected_before_factory(self):
        for flag in ("--alarm-hide", "alarm-hide", "alarm_hide", "--alarm-hide=true"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "alarm-hide"):
                replay(replace(self.meta, flags=("smooth", flag)), self.ticks,
                       lambda _: self.fail("unsupported trace reached factory"))

    def test_receipt_required(self):
        for meta in (replace(self.meta, sha="abcdef"), replace(self.meta, route="")):
            with self.assertRaises(ValueError):
                replay(meta, self.ticks, self.fresh)
