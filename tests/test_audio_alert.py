"""GP-22 reaction: synthetic observations + queued events via Session.step."""
import queue
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import play
from bot.game import Hands
from bot.motor import Command
from bot.profile import load
from bot.state import Reflex
from tests.encounters import DetectorFeed, enemy
from tests.test_flee import follower
from tests.test_game import Fake
from tests.test_play import Window


class AlertActionLogTest(unittest.TestCase):
    def test_records_first_occurrence_of_each_action_per_alert(self):
        from bot.cue import DangerAlert
        events = []
        alert = DangerAlert(lambda kind, **data: events.append((kind, data)))
        self.assertTrue(alert.offer(10., 10., .8, 10.))
        alert.action(10.1, 'follow_route', known_shelter=None)
        alert.action(10.2, 'visual_priority')
        alert.action(10.3, 'follow_route', known_shelter=None)
        alert.action(10.4, 'visual_priority')
        alert.spend(10.5, 'hide_attempt')
        self.assertTrue(alert.spent)
        alert.advance(30.)
        self.assertFalse(alert.active)
        self.assertTrue(alert.offer(35., 35., .8, 10.))
        self.assertFalse(alert.spent)
        alert.action(35.1, 'follow_route', known_shelter=21)
        actions = [data for kind, data in events if kind == 'alert_action']
        self.assertEqual([(data['time'], data['action']) for data in actions], [
            (10.1, 'follow_route'), (10.2, 'visual_priority'),
            (10.5, 'hide_attempt'), (35.1, 'follow_route')])
        self.assertEqual(actions[-1]['known_shelter'], 21)
        self.assertEqual(sum(kind == 'alert_start' for kind, _ in events), 2)
        self.assertEqual(sum(kind == 'alert_end' for kind, _ in events), 1)


class AudioAlertTest(unittest.TestCase):
    def make(self, flag=True, device=True):
        window, sink, events = Window(), Fake(), []
        profile = replace(load('fnaf'), enemies_model=None)
        session = play.Session(profile, window, Hands(sink, window.focused, 1),
                               lambda kind, **data: events.append((kind, data)),
                               offline=True, audio_alert=flag)
        f = session.follower = follower()
        f.route.matcher = SimpleNamespace(features=lambda _: (None, None))
        f.route.locate = lambda *_: None
        f.step = Mock(return_value=Command(frozenset({'w'})))
        session.eyes = DetectorFeed()
        if device:
            with patch.object(play, 'time') as clock, patch.object(play, 'Listener') as listener:
                clock.monotonic.return_value = 10.
                listener.return_value = SimpleNamespace(events=queue.Queue(), close=lambda: True)
                session.start_audio()
        self.addCleanup(session.close)
        return session, f, events, sink

    def tick(self, session, at, hide=False, exit=False, enemies=(), playing=True):
        if session.eyes:
            session.eyes.seen = (at, enemies)
        with (patch.object(play, 'time') as clock, patch.object(session.observer, 'observe') as obs,
              patch.object(session.observer, 'over', return_value=False)):
            clock.monotonic.return_value = at
            obs.return_value = Reflex(at, playing=playing, hide_prompt=hide, exit_prompt=exit)
            self.assertTrue(session.step())
        return set(session.hands.down)

    def cue(self, session, at):
        session.audio.events.put(('danger_cue', at, {'rate': 48000, 'score': .8}))

    def test_flag_off_and_no_device_leave_route_commands_identical(self):
        for flag, device in ((False, True), (True, False)):
            s, f, events, _ = self.make(flag, device)
            if device:
                self.cue(s, 10.1)
            self.assertEqual(self.tick(s, 10.2, hide=True), {'w'})
            self.assertEqual(self.tick(s, 10.4, hide=True), {'w'})
            self.assertFalse(s.hiding.active)
            self.assertFalse(any(k.startswith('alert_') for k, _ in events))

    def test_fresh_cue_hides_on_stable_prompt_but_never_turns_or_runs(self):
        s, f, events, sink = self.make()
        self.cue(s, 10.1)
        self.assertEqual(self.tick(s, 10.2), {'w'})
        self.assertEqual(self.tick(s, 11., hide=True), set())
        self.assertEqual(self.tick(s, 11.2, hide=True), {'e'})
        self.assertFalse(f.fleeing)
        self.assertFalse(any(isinstance(i, int) for i in sink.sent))
        self.assertEqual(f.place, 20)
        self.assertEqual(f.history.pending, set())
        kinds = [k for k, _ in events]
        self.assertIn('danger_cue', kinds)
        self.assertIn('alert_start', kinds)
        self.assertIn('alert_action', kinds)
        self.assertIn('hide_start', kinds)
        self.assertTrue(any(k == 'alert_action' and d['action'] == 'hide_attempt' for k, d in events))

    def test_stale_before_session_and_future_events_rejected(self):
        for source_time, tick_time in ((10.1, 11.2), (9.9, 10.1), (12., 11.)):
            s, _, events, _ = self.make()
            self.cue(s, source_time)
            self.assertEqual(self.tick(s, tick_time, hide=True), {'w'})
            self.assertFalse(any(k == 'alert_start' for k, _ in events))

    def test_twenty_second_alert_does_not_extend_and_cooldown(self):
        s, _, events, _ = self.make()
        self.cue(s, 10.)
        self.tick(s, 10.)
        self.cue(s, 29.)
        self.tick(s, 29.)
        self.cue(s, 30.1)
        self.assertEqual(self.tick(s, 30.2, hide=True), {'w'})
        self.assertEqual(self.tick(s, 30.4, hide=True), {'w'})
        self.assertEqual(sum(k == 'alert_start' for k, _ in events), 1)
        self.assertEqual(sum(k == 'alert_end' for k, _ in events), 1)
        self.cue(s, 35.1)
        self.tick(s, 35.2, hide=True)
        self.assertEqual(self.tick(s, 35.4, hide=True), {'e'})
        self.assertEqual(sum(k == 'alert_start' for k, _ in events), 2)

    def test_only_one_hide_attempt_per_alert_even_if_entry_fails(self):
        s, f, events, _ = self.make()
        self.cue(s, 10.)
        self.tick(s, 10., hide=True)
        self.assertEqual(self.tick(s, 10.2, hide=True), {'e'})
        self.tick(s, 10.7, hide=False)
        self.tick(s, 13.3, hide=False)
        self.assertEqual(s.hiding.phase, 'idle')
        self.assertEqual(self.tick(s, 13.5), {'w'})
        self.cue(s, 15.)
        for t in (15., 15.2):
            self.assertEqual(self.tick(s, t, hide=True), {'w'})
        self.assertEqual(sum(k == 'hide_start' for k, _ in events), 1)
        self.assertFalse(f.fleeing)

    def test_pending_button_and_visual_chase_priority(self):
        s, f, events, _ = self.make()
        f.route.nodes[20].tap = 'e'
        f.key_node, f.key_until, f.key = 20, 12., 'e'
        f.history.pending.add(20)
        f.step.return_value = Command(frozenset({'e'}))
        self.cue(s, 10.)
        for t in (10., 10.2):
            self.assertEqual(self.tick(s, t, hide=True), {'e'})
        self.assertEqual((f.key_node, f.key_until), (20, 12.))
        self.assertFalse(s.hiding.active)
        self.tick(s, 10.4, enemies=enemy())
        self.assertTrue(f.fleeing)
        self.assertIn(20, f.history.pending)
        self.assertTrue(any(k == 'flee' for k, _ in events))

    def test_known_shelter_without_live_prompt_does_not_seek_or_turn(self):
        s, f, events, sink = self.make()
        s.shelters = Mock(nodes={20})
        s.shelters.seek.return_value = None
        self.cue(s, 10.)
        for t in (10., 10.2, 10.4):
            self.assertEqual(self.tick(s, t), {'w'})
        self.assertFalse(f.fleeing)
        self.assertFalse(any(isinstance(i, int) for i in sink.sent))
        s.shelters.begin_escape.assert_not_called()

    def test_real_route_without_prompt_is_identical_in_both_modes(self):
        from bot.route import Fix, Node
        traces = []
        for flag in (False, True):
            window, sink = Window(), Fake()
            profile = replace(load('fnaf'), enemies_model=None)
            route = SimpleNamespace(nodes=[Node(frozenset({'w'}), 0) for _ in range(50)],
                                    now=(None, True), drift=lambda _: None,
                                    locate=lambda *_: Fix(0, 40, 0, 1))
            s = play.Session(profile, window, Hands(sink, window.focused, 1),
                             lambda *a, **k: None, route=route, offline=True, audio_alert=flag)
            self.addCleanup(s.close)
            with patch.object(play, 'time') as clock, patch.object(play, 'Listener') as listener:
                clock.monotonic.return_value = 10.
                listener.return_value = SimpleNamespace(events=queue.Queue(), close=lambda: True)
                s.start_audio()
            self.cue(s, 10.)
            trace = []
            for t in (10., 10.1, 10.2, 10.3, 10.4, 10.5, 10.6):
                sink.sent.clear()
                keys = self.tick(s, t)
                trace.append((keys, list(sink.sent), s.follower.place, s.follower.heading))
            self.assertFalse(s.follower.fleeing)
            traces.append(trace)
        self.assertEqual(traces[0], traces[1])

    def test_real_route_press_hold_and_confirmation_never_cancelled(self):
        s, f, events, _ = self.make()
        del f.step  # exercise real Follower.step, including outstanding prompt check
        f.route.nodes[20].tap = 'e'
        f.press = {'e': .4}
        f.key_node, f.key_until, f.key = 20, 10.4, 'e'
        f.history.pending.add(20)
        f.success = lambda _: 0
        f.check = (20, 12.)
        self.cue(s, 10.)
        self.assertEqual(self.tick(s, 10.1, hide=True), {'e'})
        self.assertEqual(self.tick(s, 10.3, hide=True), {'e'})
        self.assertEqual(self.tick(s, 10.5, hide=True), set())
        self.assertEqual(self.tick(s, 10.7, hide=True), set())
        self.assertFalse(s.hiding.active)
        self.assertEqual(f.history.pending, {20})
        self.assertEqual(f.history.tries, {20: 1})
        self.assertEqual(f.check, (20, 12.))
        self.assertTrue(any(k == 'alert_action' and d['action'] == 'press_pending' for k, d in events))

    def test_remembered_shelter_is_a_hint_and_live_prompt_still_required(self):
        from bot.hiding import ShelterMemory
        from bot.route import Fix
        s, f, events, _ = self.make()
        s.shelters = ShelterMemory(f.route, None, s.log)
        s.shelters.nodes.add(21)
        s.shelters.fix, s.shelters.fix_at = Fix(20, 30, 0, 1), 10.
        self.cue(s, 10.)
        self.assertEqual(self.tick(s, 10.1), {'w'})
        self.assertTrue(any(k == 'alert_action' and d.get('known_shelter') == 21 for k, d in events))
        self.assertIsNone(s.shelters.target)
        self.assertEqual(self.tick(s, 10.3, hide=True), set())
        self.assertEqual(self.tick(s, 10.5, hide=True), {'e'})

    def test_audio_error_ends_alert_and_pause_does_not_rearm(self):
        s, _, events, _ = self.make()
        self.cue(s, 10.)
        self.tick(s, 10.)
        s.audio.events.put(('audio_error', 10.2, {'error': 'disconnected'}))
        self.assertEqual(self.tick(s, 10.2, hide=True), {'w'})
        self.assertEqual(self.tick(s, 10.4, hide=True), {'w'})
        self.cue(s, 10.5)
        self.tick(s, 10.5)
        self.assertEqual(sum(k == 'alert_start' for k, _ in events), 1)
        self.assertTrue(any(k == 'alert_end' and d['reason'] == 'audio_error' for k, d in events))
        # A queued fresh event drained at Session.close must be logged, not acted on.
        other, _, later, _ = self.make()
        self.cue(other, 11.)
        with patch.object(play, 'time') as clock:
            clock.monotonic.return_value = 11.1
            other.close()
        self.assertIn('danger_cue', [k for k, _ in later])
        self.assertNotIn('alert_start', [k for k, _ in later])
