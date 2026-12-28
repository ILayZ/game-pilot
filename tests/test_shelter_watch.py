"""GP-27 synthetic watch UI: no game, screenshots or actual input."""
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np

import play
from bot.game import Hands
from bot.profile import load
from tests.encounters import DetectorFeed, enemy
from tests.test_flee import follower
from tests.test_game import Fake
from tests.test_play import Window


class Sink(Fake):
    def click_at(self, point, allowed):
        if not allowed():
            return False
        self.sent.append(("click", point))
        return True


class ShelterWatchTest(unittest.TestCase):
    def setUp(self):
        self.window, self.sink, self.events = Window(), Sink(), []
        self.profile = replace(load("fnaf"), enemies_model=None,
                               watch_camera_tab=(.2,.1), shelter_cameras=((.8,.8),(.9,.8)))
        self.hands = Hands(self.sink, self.window.focused, 1)
        self.session = play.Session(self.profile, self.window, self.hands,
                                    lambda kind, **data: self.events.append((kind, data)),
                                    offline=True, shelter_cameras=True)
        self.f = self.session.follower = follower()
        self.session.eyes = DetectorFeed()
        self.session.eyes.show = Mock()
        self.session.shelter_watch.assess = Mock(return_value="unknown")
        self.addCleanup(self.session.close)
        self.session.hiding._entered(0., self.f.place, "synthetic")
        self.room = self.window.image.copy() // 2
        observer = self.session.observer
        h, w = observer.exit_template.shape
        x,y,_,_ = observer.exit_area
        self.room[y:y+h, x:x+w] = observer.exit_template[..., None]
        self.watch = self.room.copy()
        self.watch[4:14, 200:900] = self.profile.menu_bar
        self.dark = np.zeros_like(self.room)

    def tick(self, at, watch=False, frame=None, enemies=()):
        self.window.image = frame if frame is not None else self.watch if watch else self.room
        self.session.eyes.seen = (at, enemies)
        with patch.object(play.time, "monotonic", return_value=at):
            return self.session.step()

    def keys(self, key):
        return [v for v in self.sink.sent if v == (key, True)]

    def events_named(self, name):
        return [v for k,v in self.events if k == name]

    def open(self):
        self.assertTrue(self.tick(.1))
        self.assertTrue(self.tick(.2, watch=True))
        self.assertEqual(len(self.keys("tab")), 1)

    def close_cameras(self, retry=False):
        self.open()
        for t in (.3,.6,1.,2.,2.2,3.8,4.,4.2):
            self.tick(t, watch=True)
        self.assertGreaterEqual(len(self.keys("tab")), 2)
        if retry:
            self.tick(5.8, watch=True)
            self.assertEqual(len(self.keys("tab")), 3)
        closed = 5.9 if retry else 4.3
        self.tick(closed)
        self.assertTrue(self.events_named("watch_closed"))
        return closed

    def test_normal_flow_two_cameras_then_exit(self):
        closed = self.close_cameras()
        self.assertEqual(self.session.shelter_watch.assess.call_count, 2)
        self.assertEqual(self.events_named("watch_camera")[0]["assessment"], "unknown")
        self.assertFalse(any(self.keys("e")))
        for i in range(10):
            self.tick(12 + .2*i)
        self.assertTrue(self.keys("e"))
        self.assertGreaterEqual(closed, 0)
        self.assertEqual([x for x in self.sink.sent if x[0] == "click"],
                         [("click",(.2,.1)),("click",(.8,.8)),("click",(.9,.8))])

    def test_open_never_confirmed_retries_twice_and_no_camera_click(self):
        for t in (.1,.2,1.8,2.,3.5):
            self.assertTrue(self.tick(t))
        self.assertEqual(len(self.keys("tab")), 2)
        self.assertTrue(self.events_named("watch_failed"))
        self.assertFalse(any(x[0] == "click" for x in self.sink.sent))

    def test_close_retries_and_danger_keeps_hide_to_hard_limit(self):
        self.session.shelter_watch.assess.return_value = "danger"
        self.close_cameras(retry=True)
        for t in (12.,15.,20.,29.9):
            self.assertTrue(self.tick(t))
            self.assertFalse(self.keys("e"))
        self.tick(30.)
        self.assertTrue(self.keys("e"))

    def test_camera_frames_never_reach_route_or_enemy_detection(self):
        self.open()
        self.session.eyes.show.reset_mock()
        self.f.step = Mock(side_effect=AssertionError("camera entered route"))
        self.f.listen = Mock(side_effect=AssertionError("camera entered route input confirmation"))
        for t in (.5,.8,1.5,2.1):
            self.tick(t, watch=True, enemies=enemy())
        self.session.eyes.show.assert_not_called()
        self.f.step.assert_not_called()
        self.f.listen.assert_not_called()
        self.assertFalse(self.f.fleeing)

    def test_focus_loss_releases_and_no_more_input(self):
        self.open()
        before = len(self.keys("tab"))
        self.window.front = False
        self.assertFalse(self.tick(.3, watch=True))
        self.assertEqual(self.hands.down, set())
        self.assertEqual(len(self.keys("tab")), before)
        self.assertTrue(self.events_named("watch_failed"))

    def test_game_over_and_pause_do_not_touch_watch(self):
        for name in ("over","pause"):
            with self.subTest(name=name):
                self.setUp()
                self.open()
                image = self.watch.copy()
                observer = self.session.observer
                template = getattr(observer,name+"_template")
                x,y,_,_ = getattr(observer,name+"_area")
                h,w = template.shape
                image[y:y+h,x:x+w] = template[...,None]
                before = len(self.sink.sent)
                self.assertFalse(self.tick(.3, frame=image))
                self.assertFalse(any(x[0] == "click" or x == ("tab",True)
                                     for x in self.sink.sent[before:]))

    def test_outside_point_is_rejected(self):
        self.assertFalse(self.hands.click_at((1.1,.5)))
        self.assertFalse(self.hands.click_at((-.1,.5)))
        self.assertEqual(self.sink.sent, [])

    def test_close_not_confirmed_stops_without_exit_input(self):
        self.open()
        for t in (.3,.6,1.,2.,2.2,3.8,4.,4.2,5.8):
            self.tick(t, watch=True)
        self.assertFalse(self.tick(7.5, watch=True))
        self.assertEqual(self.session.finished, "close_not_confirmed")
        self.assertEqual(self.hands.down, set())
        self.assertFalse(self.keys("e"))

    def test_unexpected_late_open_after_failure_does_not_enter_detector(self):
        for t in (.1,.2,1.8,2.,3.5):
            self.assertTrue(self.tick(t))
        self.session.eyes.show.reset_mock()
        self.assertFalse(self.tick(3.6, watch=True, enemies=enemy()))
        self.session.eyes.show.assert_not_called()

    def test_unknown_after_long_watch_still_needs_one_second_fresh_clear(self):
        self.session.hiding.hidden_at = -9.
        end = self.close_cameras()
        self.assertFalse(self.keys("e"))
        for t in (end+.1, end+.3, end+.5, end+.7, end+.9):
            self.tick(t)
            self.assertFalse(self.keys("e"))
        self.tick(end+1.2)
        self.assertTrue(self.keys("e"))

    def test_alarm_can_extend_hiding_with_camera_unknown(self):
        from bot.hiding import GuardAlarm
        self.session.alarm = GuardAlarm(self.session.log)
        self.session.alarm.hiding = True
        self.session.alarm.until = 28.
        self.close_cameras()
        for t in (12.,15.,20.,27.9):
            self.tick(t)
            self.assertFalse(self.keys("e"))
        self.tick(30.)
        self.assertTrue(self.keys("e"))


class WindowsClickTest(unittest.TestCase):
    def test_click_requires_actual_system_cursor_in_game_bounds(self):
        import ctypes
        from bot.game import WindowsInput
        gui = Mock()
        gui.GetClientRect.return_value = (0,0,1000,800)
        gui.ClientToScreen.return_value = (100,200)
        gui.WindowFromPoint.return_value = 10
        window = Mock(hwnd=10, gui=gui)
        native = Mock()
        native.user32.SetCursorPos.return_value = True
        backend = WindowsInput(window)
        with (patch.object(ctypes, "windll", native, create=True),
              patch.object(backend, "_send") as sent):
            # Valid configured point, but actual cursor was moved outside.
            gui.GetCursorPos.return_value = (0,0)
            self.assertFalse(backend.click_at((.5,.5), lambda: True))
            sent.assert_not_called()
            self.assertFalse(backend.click_at((1.,.5), lambda: True))
            sent.assert_not_called()
            gui.GetCursorPos.return_value = (600,600)
            self.assertTrue(backend.click_at((.5,.5), lambda: True))
            self.assertEqual([call.kwargs["mouse"].flags for call in sent.call_args_list],
                             [0x0002,0x0004])
