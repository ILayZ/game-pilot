import unittest
from unittest.mock import patch

import play
from bot.patrol import Patrol
from tests.benchmark_recorder import session_for
from tests.encounters import enemy


def guard(angle=0, height=.35):
    return enemy("guard", angle, height)


class PatrolTest(unittest.TestCase):
    def setUp(self):
        self.s = session_for(None)
        self.addCleanup(self.s.close)
        self.s.eyes.show = lambda *_: None
        self.clock = self.enterContext(patch.object(play, "time"))
        self.events = []
        self.s._log = lambda kind, **data: self.events.append(kind)

    def tick(self, t, detections=(), age=0):
        self.clock.monotonic.return_value = 10 + t
        self.s.eyes.seen = 10 + t - age, detections
        self.s.step()
        return set(self.s.hands.down)

    def test_default_and_close_never_stop(self):
        self.assertIsNone(self.s.patrol)
        for i in range(3):
            self.assertIn("w", self.tick(i*.2, guard()))
        self.s.patrol = Patrol()
        for i in range(3, 8):
            self.assertIn("w", self.tick(i*.2, guard(height=.4)))

    def test_grab_freezes_place_and_heading_then_goes_on(self):
        """Прогон 20261230_033835: за время захвата насчитали узлы 138-144 и поворот, а камера и место не менялись."""
        self.tick(0)
        self.tick(.2)
        f = self.s.follower
        place, heading = f.place, f.heading
        for i in range(8):
            self.assertFalse(self.tick(.4 + i*.2, guard(height=1.)))
        self.assertEqual((f.place, f.heading, f.search), (place, heading, 0))
        self.assertFalse(self.tick(2.0))         # охранник только что пропал: ещё держит
        self.assertIn("w", self.tick(2.4))
        self.assertEqual(self.events.count("guard_grab"), 1)
        self.assertEqual(self.events.count("guard_grab_end"), 1)

    def test_grab_has_a_limit_and_needs_a_close_fresh_guard(self):
        self.assertIn("w", self.tick(0, guard(height=.9)))
        self.assertIn("w", self.tick(.2, guard(height=1.), age=.6))
        self.assertFalse(self.tick(.4, guard(height=1.)))
        for i in range(1, 15):
            self.tick(.4 + i*.2, guard(height=1.))
        self.assertIn("w", self.tick(3.6, guard(height=1.)))

    def test_crossing_dropout_and_close_interrupt(self):
        self.s.patrol = Patrol()
        self.tick(0, guard(-26))
        place = self.s.follower.place
        side = self.tick(.2, guard(-16))
        self.assertTrue(side & {"a", "d"})
        self.assertEqual(self.tick(.4), side)
        self.assertEqual(self.s.follower.place, place)
        self.assertIn("w", self.tick(.6, guard(0, .45)))
        self.assertFalse(self.s.follower.fleeing)

    def test_light_selects_side_and_does_not_flip(self):
        for x, key in [(420, "d"), (620, "a")]:
            with self.subTest(key=key):
                self.s.patrol = Patrol()
                t = 0 if key == "d" else 2
                image = self.s.window.grab()
                image[:] = 70
                image[590:645, x:x+110] = 250
                self.tick(t, guard(0, .22))
                self.assertIn(key, self.tick(t+.2, guard(0, .3)))
                image[:] = image[:, ::-1].copy()
                self.assertIn(key, self.tick(t+.4, guard(0, .32)))

    def test_departing_off_path_and_stale(self):
        self.s.patrol = Patrol()
        for i, a in enumerate([2, 12, 22, 32, 32, 32]):
            self.assertIn("w", self.tick(i * .2, guard(a)))
        self.assertIn("w", self.tick(2, guard(), .7))
        self.assertIn("w", self.tick(2.2, guard(), .7))

    def test_chaser_preempts_step(self):
        self.s.patrol = Patrol()
        self.tick(0, guard(0, .25))
        self.assertTrue(self.tick(.2, guard()) & {"a", "d"})
        self.assertIn("s", self.tick(.4, guard() + enemy()))
        self.assertTrue(self.s.follower.fleeing)

    def test_timeout_and_pass(self):
        self.s.patrol = Patrol(.5)
        for i in range(17):
            keys = self.tick(i*.2, guard())
            self.assertTrue(keys)
            if i > 5:
                self.assertIn("w", keys)
        self.assertEqual(self.events.count("guard_recover"), 1)
        self.assertEqual(self.events.count("guard_pass"), 1)

    def test_clear_resumes_without_escape(self):
        self.s.patrol = Patrol(1.)
        self.tick(0, guard())
        self.tick(.2, guard())
        self.assertIn("w", self.tick(.9))
        self.assertIn("guard_clear", self.events)
        self.assertFalse(self.s.follower.search)
