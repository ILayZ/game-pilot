import unittest
from unittest.mock import patch

import play
from tests.benchmark_recorder import session_for
from tests.encounters import enemy


def guard(angle=0):
    return enemy("guard", angle)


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

    def test_crossing_dropout_and_clear(self):
        self.assertIn("w", self.tick(0, guard(-26)))
        place = self.s.follower.place
        for t, seen in [(.2, guard(-16)), (.4, ()), (.6, guard(0)), (.8, guard(11))]:
            self.assertFalse(self.tick(t, seen))
            self.assertEqual(self.s.follower.place, place)
        self.assertIn("w", self.tick(1.4, guard(30)))
        self.assertFalse(self.s.follower.fleeing)
        self.assertEqual(self.events.count("guard_wait"), 1)
        self.assertEqual(self.events.count("guard_clear"), 1)

    def test_departing_off_path_and_stale(self):
        for i, a in enumerate([2, 12, 22, 32, 32, 32]):
            self.assertIn("w", self.tick(i * .2, guard(a)))
        self.assertIn("w", self.tick(2, guard(), .7))
        self.assertIn("w", self.tick(2.2, guard(), .7))

    def test_chaser_preempts_wait(self):
        self.tick(0, guard())
        self.assertFalse(self.tick(.2, guard()))
        self.assertIn("s", self.tick(.4, guard() + enemy()))
        self.assertTrue(self.s.follower.fleeing)

    def test_timeout_triggers_one_recovery_then_goes_on_if_still_blocked(self):
        """Стоять перед охранником нельзя: он светит, и приходит Чика. Попытку не прекращаем."""
        self.s.patrol.timeout = .5
        self.tick(0, guard())
        self.tick(.2, guard())
        for i in range(2, 30):
            keys = self.tick(i*.2, guard())
            self.assertFalse(self.s.finished)
            if "guard_pass" in self.events:
                break
            self.assertFalse(keys & {"a", "d", "w"})
        self.assertEqual(self.events.count("guard_recover"), 1)
        self.assertEqual(self.events.count("guard_pass"), 1)
        after = [self.tick((i + k) * .2, guard()) for k in range(1, 15)]
        self.assertTrue(all("w" in keys for keys in after))
        self.assertEqual(self.events.count("guard_wait"), 1)

    def test_comparison(self):
        from tests.guard_replay import compare
        self.assertEqual(list(compare()), [("baseline", 2, 0, 0), ("patrol", 0, 0, 2400)])
