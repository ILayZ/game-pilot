"""GP-19: synthetic offline route escape; no game frames or network."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import play
from bot.game import Hands
from bot.hiding import THREAT_MEMORY
from bot.profile import load
from bot.state import Reflex
from tests.encounters import DetectorFeed, enemy
from tests.test_flee import follower
from tests.test_game import Fake
from tests.test_play import Window


class HidingTest(unittest.TestCase):
    def setUp(self):
        self.window, self.sink, self.events = Window(), Fake(), []
        self.profile = replace(load("fnaf"), enemies_model=None)
        self.hands = Hands(self.sink, self.window.focused, 1)
        self.session = play.Session(self.profile, self.window, self.hands,
                                    lambda kind, **data: self.events.append((kind, data)),
                                    offline=True)
        self.f = self.session.follower = follower()
        self.f.route.matcher = SimpleNamespace(features=lambda _: (None, None))      # nothing is recognised
        self.f.route.locate = lambda *_: None
        self.session.eyes = DetectorFeed()
        self.addCleanup(self.session.close)

    def tick(self, t, hide=False, exit=False, enemies=(), playing=True):
        self.session.eyes.seen = (t, enemies)
        self.session.state = self.session.state.sense(
            Reflex(t, playing=playing, hide_prompt=hide, exit_prompt=exit))
        self.sink.sent.clear()
        with patch.object(self.session.observer, "over", return_value=False):
            active = self.session._follow(self.window.image, t)
        return active, set(self.hands.down)

    def test_escape_stable_prompt_enters_and_waits(self):
        self.tick(10, hide=True, enemies=enemy())
        self.assertEqual(self.tick(10.2, hide=True, enemies=enemy())[1], {"e"})
        self.assertEqual(self.tick(10.5, exit=True)[1], {"e"})
        self.assertEqual(self.tick(10.7, exit=True)[1], set())
        self.assertEqual(self.tick(11.0, exit=True)[1], set())
        self.assertIn("hide_entered", [k for k, _ in self.events])
        self.assertEqual(self.f.place, 20)
        self.assertFalse(any(isinstance(i, int) for i in self.sink.sent))

    def enter(self):
        self.tick(10., hide=True, enemies=enemy())
        self.tick(10.2, hide=True, enemies=enemy())
        self.tick(10.7, exit=True)
        self.tick(10.9, exit=True)
        self.assertEqual(self.session.hiding.phase, "hidden")

    def test_flicker_does_not_press(self):
        self.tick(10., hide=True, enemies=enemy())
        for t, prompt in [(10.2, False), (10.4, True), (10.6, False)]:
            self.assertNotIn("e", self.tick(t, hide=prompt, enemies=enemy())[1])
        self.assertNotIn("hide_start", [k for k, _ in self.events])

    def test_prompt_during_recovery_after_the_threat_is_gone(self):
        """Run 204343, 27 Dec 2026: the chase ended ~10 s before the bot stood at a stroller, still lost."""
        self.tick(10., enemies=enemy())
        t = 10.
        while self.f.fleeing or not self.f.search:
            t += .2
            self.tick(t)
            self.assertLess(t, 25)
        self.assertGreater(t - 10, THREAT_MEMORY)
        self.tick(t + .2, hide=True)
        self.assertEqual(self.tick(t + .4, hide=True)[1], {"e"})

    def test_lost_beside_a_guard_hides_without_a_chase(self):
        """Run 202308, 27 Dec 2026: lost after a guard, no escape was ever started."""
        self.f.search = 1
        self.f.look_at = 10.
        self.tick(10., hide=True, enemies=enemy("guard"))
        self.assertFalse(self.f.fleeing or self.f.recovery)
        self.assertEqual(self.tick(10.2, hide=True, enemies=enemy("guard"))[1], {"e"})

    def test_lost_without_a_threat_does_not_hide(self):
        self.f.search = 1
        self.f.look_at = 10.
        for t in (10., 10.2, 10.4):
            self.assertNotIn("e", self.tick(t, hide=True)[1])
        self.assertFalse(self.session.hiding.active)

    def test_dark_frame_after_a_failed_entry_continues_the_escape(self):
        self.tick(10., hide=True, enemies=enemy())
        self.tick(10.2, hide=True, enemies=enemy())
        self.tick(10.7, hide=True)
        self.assertTrue(self.tick(13.2, playing=False)[0])
        self.assertEqual(self.session.hiding.phase, "idle")
        self.assertTrue(self.tick(13.4)[1])
        self.assertIsNone(self.session.finished)

    def test_pushed_out_does_not_wait_in_the_open(self):
        self.enter()
        for t in (11.1, 11.3, 11.5):              # menu or static tells nothing
            self.tick(t, playing=False)
        self.assertEqual(self.session.hiding.phase, "hidden")
        for i in range(12):                       # a second of doubt, one press of the exit key
            self.tick(11.7 + .2 * i)
        self.assertEqual(self.session.hiding.phase, "idle")
        self.assertTrue(self.f.recovery)
        self.assertIn(("hide_exit_attempt", "exit_prompt_lost"), [(k, d.get("reason")) for k, d in self.events])

    def test_exit_prompt_lost_inside_presses_exit_before_walking(self):
        # 28.12 (074005): подсказка пропала на девятой секунде, а мы всё ещё в коляске
        self.f.flee(0)
        for t, seen in ((0, dict(hide=True)), (.2, dict(hide=True)), (.7, {}), (.75, dict(exit=True))):
            self.tick(t, **seen)
        self.assertEqual(self.session.hiding.phase, "hidden")
        self.tick(3, exit=True)
        self.tick(3.1)
        self.assertEqual(self.tick(4.2)[1], {"e"})
        self.assertEqual(self.tick(4.5)[1], {"e"})          # держим полное время
        for t in (4.7, 4.8, 5.0):
            self.tick(t)
        self.assertEqual(self.session.hiding.phase, "idle")
        self.assertIsNone(self.session.hiding.failure)

    def test_seen_from_outside_does_not_climb_back(self):
        self.f.flee(0)
        for t, seen in ((0, dict(hide=True)), (.2, dict(hide=True)), (.7, {}), (.75, dict(exit=True)), (3, dict(hide=True))):
            self.tick(t, **seen)
        self.assertNotIn("e", self.tick(4.2, hide=True)[1])
        self.assertEqual(self.session.hiding.phase, "idle")

    def test_button_answer_that_arrives_while_hiding_counts(self):
        self.f.route.nodes[20].tap = "e"
        self.f.history.pending.add(20)
        self.f.success = lambda gray: int(gray[0, 0] > 250)
        self.f.asked = 20
        self.enter()
        self.assertEqual(self.f.history.confirmed, set())
        self.window.image[:] = 255
        self.tick(11.1, exit=True)
        self.assertEqual((self.f.history.pending, self.f.history.confirmed), (set(), {20}))
        self.assertIn("interaction_confirmed", [k for k, _ in self.events])

    def test_no_threat_or_template(self):
        from unittest.mock import Mock
        self.f.step = Mock(return_value=play.Command(frozenset({"w"})))
        self.tick(10., hide=True)
        self.assertEqual(self.tick(10.3, hide=True)[1], {"w"})
        self.assertFalse(self.session.hiding.active)
        self.session.hiding = None
        self.assertEqual(self.tick(11., hide=True, enemies=enemy())[1], {"w"})

    def test_entry_retry_is_bounded_and_pending_preserved(self):
        self.f.route.nodes[20].tap = "e"
        self.f.history.pending.add(20)
        self.tick(10., hide=True, enemies=enemy())
        self.assertEqual(self.tick(10.2, hide=True, enemies=enemy())[1], {"e"})
        self.assertEqual(self.tick(10.7, hide=True)[1], set())
        self.assertEqual(self.tick(13.2, hide=True)[1], {"e"})
        self.assertEqual(self.tick(13.7, hide=True)[1], set())
        self.assertEqual(self.tick(16.2, hide=True)[1], set())
        self.assertEqual(self.session.hiding.phase, "idle")
        self.assertIn("hide_failed", [k for k, _ in self.events])
        self.assertNotIn("e", self.tick(16.4, hide=True, enemies=enemy())[1])
        self.assertEqual(self.f.history.pending, {20})
        self.assertEqual(self.f.history.held, set())
        self.assertEqual(self.f.history.confirmed, set())
        self.assertEqual(self.f.history.tries, {})

    def test_guard_extends_stay_then_clear_exit_and_reappearance(self):
        self.enter()
        for i in range(1, 66):
            t = 10.9 + .2 * i
            self.assertEqual(self.tick(t, exit=True, enemies=enemy("guard"))[1], set())
        for i in range(1, 6):
            self.assertEqual(self.tick(t + .2 * i, exit=True)[1], set())
        now = t + 1.4
        self.assertEqual(self.tick(now, exit=True)[1], {"e"})
        self.assertEqual(self.tick(now + .5, exit=True)[1], set())
        self.assertEqual(self.tick(now + .7)[1], set())
        self.assertEqual(self.tick(now + .9)[1], set())
        self.assertEqual(self.session.hiding.phase, "idle")
        self.assertEqual(self.f.search, 1)
        self.assertTrue(self.f.recovery)
        active, keys = self.tick(now + 1.1, enemies=enemy())
        self.assertTrue(active)
        self.assertTrue(keys & {"a", "s", "d"})
        self.assertTrue(self.f.fleeing)
        self.assertIn("hide_left", [k for k, _ in self.events])

    def leave(self):
        self.enter()
        t = 10.9
        while "e" not in self.hands.down:
            t += .2
            self.tick(t, exit=True)
            self.assertLess(t, 30)
        self.tick(t + .5, exit=True)
        self.tick(t + .7)
        self.tick(t + .9)
        self.assertEqual(self.session.hiding.phase, "idle")
        return t + .9

    def test_does_not_climb_back_without_a_new_threat(self):
        """Run 031202, 28 Dec 2026: left the shelter, was finding the route and hid again for 14 s."""
        left = self.leave()
        recovery, self.f.recovery, self.f.search = self.f.recovery, None, 0      # found the route for a moment
        with patch.object(self.f, "step", return_value=play.Command()):
            self.tick(left + .2)
        self.f.recovery, self.f.search = recovery, 1                              # and lost it again
        for i in range(2, 30):
            self.assertNotIn("e", self.tick(left + .2 * i, hide=True)[1])
        self.assertEqual([k for k, _ in self.events].count("hide_start"), 1)

    def test_climbs_back_when_a_threat_appears_again(self):
        left = self.leave()
        self.tick(left + .2)
        keys = [self.tick(left + .2 + .2 * i, hide=True, enemies=enemy())[1] for i in range(1, 6)]
        self.assertIn({"e"}, keys)

    def test_guard_beside_the_shelter_does_not_send_the_bot_back(self):
        """Run 100159, 1 Jan 2027: 20 re-entries beside one guard until the time ran out."""
        left = self.leave()
        for i in range(1, 30):
            self.assertNotIn("e", self.tick(left + .2 * i, hide=True, enemies=enemy("guard"))[1])
        self.assertEqual([k for k, _ in self.events].count("hide_start"), 1)
        self.f.recovery, self.f.search, self.f.fleeing = None, 1, False      # much later the guard counts again
        later = left + play.REHIDE + 1
        keys = []
        with patch.object(self.f, "step", return_value=play.Command()):
            for i in range(5):
                self.f.search = 1
                keys.append(self.tick(later + .2 * i, hide=True, enemies=enemy("guard"))[1])
        self.assertIn({"e"}, keys)

    def test_hard_limit_and_failed_exit_stops_without_motion(self):
        self.enter()
        self.assertEqual(self.tick(40.9, exit=True, enemies=enemy())[1], {"e"})
        self.assertEqual(self.tick(41.4, exit=True)[1], set())
        self.assertEqual(self.tick(44.0, exit=True)[1], {"e"})
        self.assertEqual(self.tick(44.5, exit=True)[1], set())
        self.assertEqual(self.tick(47.0, exit=True), (False, set()))
        self.assertEqual(self.session.finished, "exit_not_confirmed")

    def test_caught_while_hidden_ends_and_releases(self):
        self.enter()
        self.hands.apply(play.Command(frozenset({"e"})))
        with patch.object(self.session.observer, "over", return_value=True):
            self.assertFalse(self.session._follow(self.window.image, 12.))
        self.assertFalse(self.hands.down)
        self.assertEqual(self.session.finished, "игра окончена")
        self.assertTrue(any(k == "hide_failed" and d["reason"] == "game_over" for k, d in self.events))

    def test_focus_loss_releases_and_close_releases(self):
        self.tick(10., hide=True, enemies=enemy())
        self.assertEqual(self.tick(10.2, hide=True, enemies=enemy())[1], {"e"})
        self.window.front = False
        self.assertFalse(self.session.step())
        self.assertEqual(self.hands.down, set())
        self.window.front = True
        self.hands.apply(play.Command(frozenset({"e"})))
        self.session.close()
        self.assertEqual(self.hands.down, set())

    def test_exit_requires_sustained_visible_play_not_menu(self):
        self.enter()
        self.tick(40.9, exit=True)
        self.tick(41.4, exit=True)
        self.tick(41.6, exit=False, playing=False)
        self.tick(41.8, exit=False)
        self.tick(42.0, exit=True)
        self.tick(42.2, exit=False)
        self.assertEqual(self.session.hiding.phase, "leave_wait")
        self.tick(42.4, exit=False)
        self.assertEqual(self.session.hiding.phase, "idle")

    def test_resume_inside_without_threat(self):
        self.assertEqual(self.tick(10., exit=True)[1], set())
        self.assertEqual(self.session.hiding.phase, "hidden")
        self.assertEqual(self.f.place, 20)

    def test_session_step_uses_offline_visual_observations(self):
        with patch.object(play, "time") as clock, patch.object(self.session.observer, "observe") as obs:
            # At the real entry point, observations and enemy results have
            # timestamps on the same monotonic clock.
            for t, expected in [(10., set()), (10.2, {"e"})]:
                clock.monotonic.return_value = t
                self.session.eyes.seen = (t, enemy())
                obs.return_value = Reflex(t, hide_prompt=True)
                self.assertTrue(self.session.step())
                self.assertEqual(self.hands.down, expected)

    def test_profile_without_hide_template_has_no_controller(self):
        session = play.Session(replace(self.profile, hide_template=None), self.window, self.hands,
                               lambda *a, **k: None, offline=True)
        self.assertIsNone(session.hiding)
        session.close()

    def test_chaser_and_detector_outage_never_count_as_clear(self):
        self.enter()
        for i in range(1, 66):
            t = 10.9 + .2 * i
            self.assertEqual(self.tick(t, exit=True, enemies=enemy())[1], set())
        # No detector results after the last positive observation.
        self.session.eyes = None
        with patch.object(self.session.observer, "over", return_value=False):
            for i in range(1, 10):
                now = t + .2*i
                self.session.state = self.session.state.sense(Reflex(now, exit_prompt=True))
                self.assertTrue(self.session._follow(self.window.image, now))
                self.assertFalse(self.hands.down)

    def test_confirmed_exit_relocalizes_without_skipping_pending(self):
        from bot.route import RECOVERY_STRONG, Fix
        self.f.route.nodes[25].tap = "e"
        self.f.history.pending.add(25)
        self.enter()
        self.tick(40.9, exit=True)
        self.tick(41.4, exit=True)
        self.tick(41.6)
        self.tick(41.8)
        self.f.route.matcher = SimpleNamespace(features=lambda _: (None, True))
        self.f.route.match = lambda _, span: Fix(23, RECOVERY_STRONG, 0, 1) if 23 in span else None
        for t in (42., 42.2, 42.4, 42.6):
            self.tick(t)
            if not self.f.search:
                break
        self.assertEqual(self.f.place, 23)
        self.assertIsNone(self.f.recovery)
        self.assertEqual(self.f.history.pending, {25})
        self.assertEqual(self.f.next_tap(), 25)
        self.assertIn("route_recovered", [k for k, _ in self.events])

    def test_weak_recovery_is_logged_and_requires_second_view(self):
        import numpy as np
        from bot.route import Fix
        from tests.test_route import view
        self.f.recover_after_hide(10.)
        self.f.route.matcher = SimpleNamespace(features=lambda _: (None, True))
        self.f.route.match = lambda _, span: Fix(23, 17, -self.f.heading, 1) if 23 in span else None
        for i in range(1, 25):
            self.window.image = np.repeat(view(self.f.heading)[..., None], 3, axis=2)
            self.tick(10 + .1 * i)
            if not self.f.search:
                break
        self.assertEqual(self.f.place, 23)
        self.assertIsNone(self.f.recovery)
        candidates = [data for kind, data in self.events if kind == "recovery_candidate"]
        self.assertEqual([(e["node"], e["points"], e["result"]) for e in candidates],
                         [(23, 17, "proposed"), (23, 17, "confirmed")])
        self.assertEqual(sum(kind == "route_recovered" for kind, _ in self.events), 1)
