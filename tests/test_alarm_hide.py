"""GP-25: synthetic detector and real offline route control."""
import unittest
from unittest.mock import Mock, patch

import play
from bot.hiding import GuardAlarm, ShelterMemory, MAX_HIDDEN
from bot.route import Fix
from bot.state import Reflex
from tests.encounters import enemy
from tests import test_hiding


class AlarmDetectorTest(unittest.TestCase):
    def test_two_distinct_fresh_results_one_alarm(self):
        events = []
        a = GuardAlarm(lambda k, **d: events.append((k, d)))
        cap = enemy("guard", height=.95)
        a.observe(10, 10, cap, True, 20)
        a.observe(10.1, 10, cap, True, 20)
        self.assertFalse(a.active)
        a.observe(10.2, 10.2, cap, True, 20)
        self.assertTrue(a.active)
        for t in (10.4, 20, 40, 45, 50):
            a.observe(t, t, cap, True, 20)
            a.advance(t)
        self.assertEqual(sum(k == "alarm_start" for k, _ in events), 1)
        self.assertFalse(a.active)

    def test_side_far_stale_and_nonplaying_break_streak(self):
        for bad, playing, age in [(enemy("guard", 16, .95), True, 0),
                                   (enemy("guard", 0, .89), True, 0),
                                   (enemy("guard", height=.95), False, 0),
                                   (enemy("guard", height=.95), True, .7)]:
            with self.subTest(bad=bad, playing=playing, age=age):
                a = GuardAlarm(lambda *a, **k: None)
                cap = enemy("guard", height=.95)
                a.observe(10, 10, cap, True, 20)
                a.observe(10.2, 10.2-age, bad, playing, 20)
                a.observe(10.4, 10.4, cap, True, 20)
                self.assertFalse(a.active)


class AlarmIntegration(unittest.TestCase):
    tick = test_hiding.HidingTest.tick

    def setUp(self):
        test_hiding.HidingTest.setUp(self)
        self.session.alarm = GuardAlarm(self.session.log)
        self.session.shelters = ShelterMemory(self.f.route, None, self.session.log)
        self.f.step = Mock(return_value=play.Command(frozenset({"w"})))

    def start(self, target):
        self.session.shelters.nodes.add(target)
        self.tick(10, enemies=enemy("guard", height=.92))
        self.session.shelters.observe(10.1, Fix(20, 35, 0, 1), False)
        self.tick(10.2, enemies=enemy("guard", height=.92))

    def test_forward_and_reverse_and_far(self):
        self.start(25)
        self.assertEqual(self.session.alarm.target, 25)
        self.assertFalse(self.f.fleeing)

    def alarm_without_a_fix(self):
        """Охранник закрыл весь экран: место в этот момент не узнать."""
        self.session.shelters.nodes.add(25)
        for t in (10., 10.2):
            self.tick(t, enemies=enemy("guard", height=.92))
        self.assertTrue(self.session.alarm.active)

    def test_waits_for_a_fix_after_the_guard_covers_the_screen(self):
        self.alarm_without_a_fix()
        self.assertNotIn("alarm_skip", [k for k, _ in self.events])
        self.f.search = 1
        self.assertEqual(self.tick(11.)[1], {"w"})             # идём, а не стоим
        self.tick(11.5, playing=False)
        self.f.search = 0
        self.session.shelters.observe(12.1, Fix(20, 35, 0, 1), False)
        self.tick(12.2)
        self.assertEqual(self.session.alarm.target, 25)
        self.assertNotIn("alarm_skip", [k for k, _ in self.events])

    def test_gives_up_when_the_place_stays_unknown(self):
        self.alarm_without_a_fix()
        for t in (11., 12., 13., 14., 14.4):
            self.assertEqual(self.tick(t)[1], {"w"})
        self.session.shelters.observe(14.5, Fix(20, 35, 0, 1), False)
        self.tick(14.6)
        self.assertIsNone(self.session.alarm.target)
        self.assertEqual([k for k, _ in self.events].count("alarm_skip"), 1)

    def test_chase_before_the_fix_drops_the_plan(self):
        self.alarm_without_a_fix()
        self.tick(10.6, enemies=enemy())
        self.assertTrue(self.f.fleeing)
        self.assertIn("alarm_skip", [k for k, _ in self.events])

    def test_grab_starts_the_alarm_but_the_choice_waits_for_release(self):
        self.session.shelters.nodes.add(15)
        self.session.alarm.grabbed(10., self.f.place)
        self.session.grab_from = 10.
        self.session.shelters.observe(10.1, Fix(20, 35, 0, 1), False)
        self.assertEqual(self.session._alarm_route(self.f, 10.2, Reflex(True), False), (False, None))
        self.assertFalse(self.session.alarm.decided)
        self.session.grab_from = None
        self.session.shelters.observe(11.5, Fix(20, 35, 0, 1), False)
        self.session._alarm_route(self.f, 11.6, Reflex(True), False)
        self.assertEqual(self.session.alarm.target, 15)
        self.assertTrue(self.f.fleeing)

    def test_a_real_grab_leads_to_the_shelter(self):
        """Охранник вплотную на настоящем такте: тревога, пауза, пока держит, потом назад к укрытию."""
        self.session.shelters.nodes.add(15)
        for t in (10., 10.2, 10.4):
            self.tick(t, enemies=enemy("guard", height=.99))
        self.assertTrue(self.session.alarm.active)
        self.assertFalse(self.f.fleeing)
        self.tick(11.2)
        self.session.shelters.observe(11.3, Fix(20, 35, 0, 1), False)
        self.tick(11.4)
        self.assertEqual(self.session.alarm.target, 15)
        self.assertTrue(self.f.fleeing)

    def test_steps_sideways_when_the_prompt_is_not_visible(self):
        """Подсказка зависит от расстояния до укрытия, а не от взгляда."""
        self.start(20)
        keys = [tuple(self.tick(10.3 + i * .1)[1]) for i in range(30)]
        self.assertEqual(keys[0], ("s",))          # сначала назад: чаще всего проскочили
        self.assertGreaterEqual(keys.count(("d",)), 8)
        self.assertGreaterEqual(keys.count(("a",)), 8)
        self.tick(13.3, hide=True)
        self.assertEqual(self.tick(13.5, hide=True)[1], {"e"})

    def test_aims_at_the_middle_of_the_places_where_the_prompt_was_seen(self):
        self.session.shelters.nodes.update({12, 13, 15, 16, 17})
        self.start(14)
        self.assertEqual(self.session.alarm.target, 15)

    def test_takes_a_shelter_met_on_the_way(self):
        """Свободного укрытия рядом не знали, но подсказка попалась сама. Позже 20 с уже не прячемся."""
        for late, key in ((11., {"e"}), (31., {"w"})):
            with self.subTest(late=late):
                self.setUp()
                self.session.alarm.grabbed(10., 20)
                self.session.alarm.decided = True
                self.tick(late, hide=True)
                self.assertEqual(self.tick(late + .2, hide=True)[1], key)

    def test_one_unclear_frame_does_not_cancel_the_plan(self):
        self.start(15)
        self.tick(10.3, playing=False)
        self.assertEqual(self.session.alarm.target, 15)
        for i in range(17):
            self.tick(10.4 + i * .1, playing=False)
        self.assertIsNone(self.session.alarm.target)

    def test_runs_until_the_shelter_and_not_only_for_the_usual_escape(self):
        self.start(15)
        self.f.place, self.f.turning_away = 19., False
        for i in range(70):              # на самом деле бежим медленнее, чем при показе
            self.f.place = 19. - i * .04
            self.tick(10.3 + i * .1)
        self.assertEqual(self.session.alarm.target, 15)
        self.assertLess(self.f.at, self.f.flee_until)

    def test_one_alarm_per_window(self):
        for t in (10., 12., 30.):
            self.session.alarm.grabbed(t, 20)
        self.assertEqual([k for k, _ in self.events].count("alarm_start"), 1)

    def test_taught_bends_do_not_prevent_the_way_back(self):
        for n in self.f.route.nodes[18:]:
            n.heading += 70
        self.start(15)
        self.assertEqual(self.session.alarm.target, 15)

    def test_reverse_corridor_rejects_unsuitable_path(self):
        self.f.route.nodes[17].tap = "e"
        self.start(15)
        self.assertIsNone(self.session.alarm.target)
        self.assertFalse(self.f.fleeing)

    def test_reverse_corridor(self):
        self.start(15)
        self.assertEqual(self.session.alarm.target, 15)
        self.assertTrue(self.f.fleeing)

    def test_far_shelter_not_selected(self):
        with patch("bot.hiding.ALARM_RANGE", 18):
            self.start(0)
        self.assertIsNone(self.session.alarm.target)
        self.assertFalse(self.f.fleeing)
        self.assertIn("alarm_skip", [k for k, _ in self.events])

    def test_pending_press_not_interrupted(self):
        self.f.key_node, self.f.key_until, self.f.key = 20, 12., "e"
        self.f.history.pending.add(20)
        self.f.step.return_value = play.Command(frozenset({"e"}))
        self.start(20)
        self.assertEqual(self.tick(10.4, hide=True)[1], {"e"})
        self.assertEqual(self.f.key_node, 20)
        self.assertFalse(self.session.hiding.active)

    def test_forward_missing_prompt_bounded(self):
        self.start(20)
        for t in (10.4, 11., 12., 13., 13.5, 13.8):
            self.tick(t)
        self.assertIsNone(self.session.alarm.target)
        self.assertEqual(self.tick(14.)[1], {"w"})
        self.assertFalse(self.session.hiding.active)

    def test_alarm_waits_until_35_seconds_or_hard_limit(self):
        self.start(20)
        self.tick(11., hide=True)
        self.assertEqual(self.tick(11.2, hide=True)[1], {"e"})
        self.tick(11.7, exit=True)
        self.tick(11.9, exit=True)
        for i in range(1, 140):
            t = 11.9 + i * .2
            self.assertEqual(self.tick(t, exit=True)[1], set())
        self.assertEqual(self.tick(42., exit=True)[1], {"e"})  # unchanged hard cap

    def test_reverse_chase_can_replace_assumed_escape(self):
        self.start(15)
        self.assertTrue(self.f.fleeing)
        self.tick(10.4, enemies=enemy(angle=21))
        self.assertIsNone(self.session.alarm.target)
        self.assertTrue(self.f.fleeing)
        self.assertEqual(self.f.escape_side, "a")
        self.assertIn("flee", [k for k, _ in self.events])

    def test_delayed_entry_holds_to_alarm_window(self):
        self.start(25)
        self.f.place = 25
        self.tick(16., hide=True)
        self.assertEqual(self.tick(16.2, hide=True)[1], {"e"})
        self.tick(16.7, exit=True)
        self.tick(16.9, exit=True)
        for i in range(1, 142):
            self.assertEqual(self.tick(16.9 + i * .2, exit=True)[1], set())
        self.assertEqual(self.tick(45.2, exit=True)[1], {"e"})
        self.tick(45.7)
        self.tick(46.)
        self.tick(46.2)
        for t in (46.4, 46.6, 46.8):
            self.assertNotIn("e", self.tick(t, hide=True)[1])
        self.assertEqual(sum(k == "hide_start" for k, _ in self.events), 1)

    def test_nonplaying_detector_gap_no_alarm(self):
        self.tick(10., enemies=enemy("guard", height=.92))
        self.tick(10.2, enemies=enemy("guard", height=.92), playing=False)
        self.tick(10.4, enemies=enemy("guard", height=.92))
        self.assertFalse(self.session.alarm.active)

    def test_visual_chase_supersedes_plan(self):
        self.start(25)
        self.tick(10.4, enemies=enemy())
        self.assertTrue(self.f.fleeing)
        self.assertIsNone(self.session.alarm.target)

    def test_flag_disabled_commands_unchanged(self):
        self.session.alarm = None
        self.session.shelters.nodes.add(20)
        for t in (10., 10.2, 10.4):
            self.assertEqual(self.tick(t, hide=True, enemies=enemy("guard", height=.9))[1], {"w"})
        self.assertFalse(self.session.hiding.active)
        self.assertNotIn("alarm_start", [k for k, _ in self.events])

    def test_real_route_press_hold_and_confirmation_not_cancelled(self):
        del self.f.step
        f = self.f
        f.route.nodes[20].tap = "e"
        f.press = {"e": .4}
        f.key_node, f.key_until, f.key = 20, 10.6, "e"
        f.history.pending.add(20)
        f.success = lambda _: 0
        f.check = (20, 12.)
        self.session.shelters.nodes.add(20)
        for t in (10., 10.2, 10.4):
            self.assertEqual(self.tick(t, hide=True, enemies=enemy("guard", height=.92))[1], {"e"})
        self.assertEqual(self.tick(10.7, hide=True)[1], set())
        self.assertFalse(self.session.hiding.active)
        self.assertEqual(f.history.pending, {20})
        self.assertEqual(f.history.tries, {20: 1})
        self.assertEqual(f.check, (20, 12.))

    def test_flag_disabled_real_route_trace(self):
        # The opt-in implementation must not change ordinary inputs on a
        # route with fresh strong fixes, including on guard frames.
        from types import SimpleNamespace
        traces = []
        del self.f.step
        f = self.f
        f.route.drift = lambda *_: None
        f.route.now = (None, True)
        f.route.matcher = SimpleNamespace(prompted=lambda *_: False)
        f.route.locate = lambda *_: Fix(int(f.place), 35, 0, 1)
        self.session.alarm = None
        for t in (10., 10.2, 10.4, 10.6):
            keys = self.tick(t, hide=True, enemies=enemy("guard", height=.9))[1]
            traces.append(keys)
        self.assertTrue(all(k == {"w", "shift"} for k in traces))
        self.assertFalse(f.fleeing or self.session.hiding.active)
