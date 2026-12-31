"""GP-21 regressions on synthetic views; no owner recordings."""
import unittest
from unittest import mock
from types import SimpleNamespace
from unittest.mock import Mock

from bot.route import CALM, FLEE, RECOVERY_LIMIT, Fix, Follower, Node, Route
from tests.test_flee import GRAY, RUN
from tests.test_route import view


def setUpModule():
    """Здесь проверяется один поиск с места, без переходов на новое (они в test_wander)."""
    limit = mock.patch("bot.route.WANDERS", 0)
    limit.start()
    unittest.addModuleCleanup(limit.stop)

READY = FLEE + CALM


class RecoveryConfirmationTest(unittest.TestCase):
    def scene(self, pick, still=False, pending=None):
        route = Route.__new__(Route)
        route.nodes = [Node(RUN, 0) for _ in range(250)]
        if pending is not None:
            route.nodes[pending].tap = "e"
        f = Follower(route, start=0)
        f.place = 181.
        f.at = 0.
        f.flee(0)
        f.place = min(159., pending) if pending is not None else 159.
        if pending is not None:
            f.history.pending.add(pending)
        f.step(GRAY, READY)
        route.matcher = SimpleNamespace(
            features=lambda _: (f.heading, True),
            prompts=lambda _: False,
            pairs=lambda *_: None,
        )
        def match(features, span):
            found = pick(features[0])
            return found if found and found.node in span else None
        route.match = Mock(side_effect=match)
        route.now = (None, True)
        route.locate = Mock(return_value=None)
        route.drift = lambda _: None
        route.known_dodge = lambda _: None
        self.f, self.route, self.now = f, route, READY
        self.still = still
        self.commands = []
        return f

    def tick(self):
        self.now += .1
        frame = view(0 if self.still else self.f.heading)
        cmd = self.f.step(frame, self.now, delay=0)
        self.commands.append(cmd)
        return cmd

    def until(self, condition, seconds=8):
        limit = self.now + seconds
        while not condition() and self.now < limit:
            self.tick()
        self.assertTrue(condition(), "condition not reached")

    def test_weak_wrong_then_no_matches_does_not_end_recovery(self):
        f = self.scene(lambda h: Fix(180, 15, -h, 1.) if abs(h) < 1 else None)
        original = f.recovery
        for _ in range(30):
            self.tick()
            self.assertIs(f.recovery, original)
            self.assertTrue(f.search)
        self.assertEqual(f.place, 159)
        self.assertTrue(any(c.turn for c in self.commands))

    def test_weak_correct_second_view_and_strong_fast_path(self):
        f = self.scene(lambda h: Fix(157 if abs(h) < 1 else 158, 17, -h, 1.))
        self.until(lambda: f.recovery is None)
        self.assertEqual(f.place, 158)
        self.assertTrue(any(c.turn for c in self.commands))
        self.assertTrue(any(e["result"] == "confirmed" for e in f.recovery_events))
        weak_time = self.now
        f = self.scene(lambda h: Fix(157, 39, -h, 1.))
        self.until(lambda: f.recovery is None)
        self.assertEqual(f.place, 157)
        self.assertFalse(any(c.turn for c in self.commands))
        self.assertLess(self.now, weak_time)

    def test_still_frame_and_wrong_heading_cannot_confirm(self):
        for still in (True, False):
            with self.subTest(still=still):
                f = self.scene(lambda h: Fix(157, 17, -h if still else 0., 1.), still=still)
                for _ in range(35):
                    self.tick()
                    self.assertTrue(f.search)
                self.assertEqual(f.place, 159)

    def test_alternating_places_do_not_extend_deadline(self):
        f = self.scene(lambda h: Fix(165 if round(h / 15) % 2 else 180, 17, -h, 1.))
        deadline = f.recovery.deadline
        self.until(lambda: f.lost or not f.search, RECOVERY_LIMIT + 1)
        self.assertTrue(f.lost)
        self.assertLessEqual(self.now, deadline + .11)
        self.assertFalse(self.commands[-1].hold or self.commands[-1].turn)

    def test_new_chase_interrupts_candidate(self):
        f = self.scene(lambda h: Fix(157, 17, -h, 1.))
        self.until(lambda: getattr(f.recovery, "candidate", None) is not None)
        now = self.now
        self.assertTrue(f.flee(now, 25))
        self.assertFalse(f.search)
        self.assertTrue(f.fleeing)
        self.assertIsNone(f.recovery.candidate)
        self.assertIn("a", self.tick().hold)
        self.assertTrue(any(e["result"] == "interrupted" for e in f.recovery_events))

    def test_same_interval_after_immediate_loss(self):
        f = self.scene(lambda h: Fix(180, 39, -h, 1.))
        old = f.recovery
        self.until(lambda: f.recovery is None)
        self.assertEqual(f.place, 180)
        accepted = self.now
        self.until(lambda: f.search, 3.)
        self.assertIs(f.recovery, old)
        self.assertEqual((f.recovery.low, f.recovery.high), (159., 181.))
        self.assertEqual(f.recovery.deadline, READY + RECOVERY_LIMIT)
        self.assertEqual(f.place, 159.)
        self.assertLess(self.now, accepted + 3.)

    def test_pending_press_limits_both_views(self):
        f = self.scene(lambda h: Fix(157 if abs(h) < 1 else 160, 17, -h, 1.), pending=158)
        for _ in range(35):
            self.tick()
            self.assertTrue(f.search)
            self.assertLessEqual(f.place, 159)
            self.assertEqual(f.history.pending, {158})
            self.assertFalse(f.history.confirmed)
            self.assertNotIn("e", self.commands[-1].hold)
        spans = [c.args[1] for c in self.route.match.call_args_list]
        self.assertTrue(spans)
        self.assertLessEqual(max(i for span in spans for i in span), 158)

    def test_rejected_view_skips_alias_not_other_views(self):
        import numpy as np
        from bot.route import Recovery
        f = self.scene(lambda h: Fix(180, 15, -h, 1.))
        r = Recovery(181.)
        complete = False
        while not complete:
            complete, fix = r.scan(self.route, view(0), 249, 0)
        self.assertEqual(fix.node, 180)
        r.reject(r.observation(fix))
        self.route.match.reset_mock()
        complete = False
        while not complete:
            complete, fix = r.scan(self.route, np.clip(view(0).astype(np.int16) + 2, 0, 255).astype(np.uint8), 249, 0)
        self.assertIsNone(fix)
        self.assertNotIn(180, [i for call in self.route.match.call_args_list for i in call.args[1]])
        complete = False
        while not complete:
            complete, fix = r.scan(self.route, view(40), 249, 40)
        self.assertEqual(fix.node, 180)

    def test_probe_is_stopped_at_deadline(self):
        f = self.scene(lambda h: Fix(180, 15, -h, 1.))
        self.until(lambda: f.recovery.candidate is not None)
        f.recovery.deadline = self.now + .05
        command = self.tick()
        self.assertTrue(f.lost)
        self.assertFalse(command.hold or command.turn)
        self.assertEqual(f.recovery_events[-1]["result"], "timeout")

    def test_provisional_fix_cannot_press_when_road_disappears(self):
        f = self.scene(lambda h: Fix(157, 39, -h, 1.), pending=158)
        self.until(lambda: f.recovery is None)
        for _ in range(12):
            cmd = self.tick()
            self.assertNotIn("e", cmd.hold)
            self.assertEqual(f.place, 157)
        self.assertEqual(f.history.pending, {158})
        self.assertFalse(f.history.confirmed)

    def test_stable_following_retires_old_corridor(self):
        f = self.scene(lambda h: Fix(157, 39, -h, 1.))
        self.until(lambda: f.recovery is None)
        self.route.locate = lambda *_: Fix(int(f.place), 39, 0., 1.)
        self.until(lambda: f.relock is None, 4.)
        self.route.locate = lambda *_: None
        self.until(lambda: f.search, 3.)
        self.assertIsNone(f.recovery)


if __name__ == "__main__":
    unittest.main()
