import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import play
from bot.west_arcade import Mission
from tests.benchmark_recorder import session_for


class MissionTest(unittest.TestCase):
    def setUp(self):
        self.m = Mission({1: "breaker_1", 2: "breaker_2", 3: "breaker_3",
                          4: "final", 5: "breaker_1"})

    def activate(self, node):
        self.m.advance()
        self.m.press(node)
        self.m.advance()
        return self.m.confirm(node)

    def test_duplicates_milestone_and_final(self):
        for i in [1, 1, 5, 2]:
            self.activate(i)
        self.assertEqual(self.m.summary()["breakers"], 2)
        self.assertFalse(self.m.summary()["milestone"])
        self.assertFalse(self.m.summary()["complete"])
        self.activate(3)
        self.assertTrue(self.m.summary()["milestone"])
        self.assertFalse(self.m.summary()["complete"])
        self.activate(4)
        self.assertTrue(self.m.summary()["final"])
        self.assertFalse(self.m.summary()["complete"])
        self.m.advance()
        self.m.finish(False)
        self.m.advance()
        self.m.finish(True)
        self.assertTrue(self.m.summary()["complete"])

    def test_unknown_conflict_stale_and_interruption(self):
        self.m.advance()
        self.m.press(1)
        self.assertEqual(self.m.confirm(1)["reason"], "stale")
        self.m.advance()
        self.assertEqual(self.m.confirm(2)["reason"], "conflict")
        self.assertEqual(self.m.confirm(77)["reason"], "unknown")
        self.assertFalse(self.m.summary()["breakers"])
        self.activate(4)
        self.assertFalse(self.m.summary()["final"])
        self.m.end()
        self.activate(1)
        self.assertFalse(self.m.summary()["breakers"])

    def test_live_session_resume_and_death(self):
        base = session_for(None)
        self.addCleanup(base.close)
        route = base.route
        route.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        route.nodes[1].tap = "e"
        (route.folder / "west_arcade.json").write_text(json.dumps({"nodes": {"1":"breaker_1"}}))
        events = []
        def start(history=None):
            s = play.Session(base.profile, base.window, base.hands,
                             lambda kind, **kw: events.append((kind, kw)),
                             route=route, offline=True, history=history)
            self.addCleanup(s.close)
            return s
        s = start()
        f = s.follower
        f.gray = base.window.grab()[:, :, 0]
        f.success = lambda _: 0
        with patch.object(f, "step", side_effect=lambda gray, now: f._press(1, now)):
            s.step()
        self.assertEqual(s.mission.summary()["breakers"], 0)
        f.success = lambda _: 1
        s.step()
        self.assertEqual(s.mission.summary()["breakers"], 1)
        history = s.history()
        s.close()
        resumed = start(history)
        self.assertEqual(resumed.mission.attempt, s.mission.attempt)
        self.assertEqual(resumed.mission.summary()["breakers"], 1)
        resumed.observer.over = lambda image: True
        self.assertFalse(resumed.step())
        self.assertIsNone(resumed.history())
        fresh = start(history)
        self.assertNotEqual(fresh.mission.attempt, s.mission.attempt)
        self.assertEqual(fresh.mission.summary()["breakers"], 0)
        self.assertFalse(fresh.follower.history.confirmed)
        logs = [d for k,d in events if k == "mission"]
        self.assertIn("confirmed", [d["reason"] for d in logs])
        self.assertTrue(all("frame_id" in d and "attempt" in d for d in logs))

    def test_route_confirmation_while_hiding_updates_mission_not_shelter_press(self):
        from tests.test_hiding import HidingTest
        from tests.encounters import enemy
        fixture = HidingTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        s, f = fixture.session, fixture.f
        mission = s.mission = Mission({20: "breaker_1"})
        f.route.nodes[20].tap = "e"
        f.history.pending.add(20)
        f.success = lambda gray: int(gray[0, 0] > 250)
        f.asked = 20
        mission.advance()
        mission.press(20)
        mission.advance()
        fixture.tick(10., hide=True, enemies=enemy())
        fixture.tick(10.2, hide=True, enemies=enemy())
        fixture.tick(10.7, exit=True)
        fixture.tick(10.9, exit=True)
        self.assertEqual(mission.pending[0], 20)
        self.assertEqual(mission.summary()["breakers"], 0)
        fixture.window.image[:] = 255
        fixture.tick(11.1, exit=True)
        self.assertEqual(mission.summary()["breakers"], 1)
        self.assertIsNone(mission.pending)
        self.assertEqual([d["reason"] for k, d in fixture.events if k == "mission"], ["confirmed"])
        s.observer.over = lambda image: True
        self.assertFalse(s._follow(fixture.window.image, 11.2))
        self.assertTrue(mission.ended)
        self.assertIn("hide_failed", [k for k, d in fixture.events])

    def waiting(self, seconds=25.):
        s = session_for(None)
        self.addCleanup(s.close)
        s.eyes = None
        s.mission = Mission({1: "breaker_1"}, waits={1: seconds})
        self.events = []
        s._log = lambda kind, **kw: self.events.append((kind, kw))
        f = s.follower
        f.history.confirmed.add(1)
        f.place = 1.
        s._log_confirmed(f, set(), 100.)
        return s, f

    def tick(self, s, f, now):
        """Правда, если бот шагнул по маршруту, а не стоял."""
        with patch.object(f, "step", return_value=play.Command(frozenset({"w"}))) as step:
            s._follow(s.window.grab(), now)
        return step.called

    def test_wait_after_breaker_stands_then_walks(self):
        s, f = self.waiting()
        self.assertFalse(self.tick(s, f, 100.1))
        self.assertFalse(s.hands.down)
        self.assertFalse(self.tick(s, f, 124.9))
        self.assertTrue(self.tick(s, f, 125.1))
        self.assertTrue(self.tick(s, f, 125.2))
        self.assertEqual([d["reason"] for k, d in self.events if k == "wait_end"], ["time"])

    def test_wait_survives_search(self):
        """Прогон 20261228_052033: в миг ответа шёл поиск дороги, ожидание пропало, поймали."""
        s, f = self.waiting()
        f.search = 1
        self.assertTrue(self.tick(s, f, 100.1))
        f.search = 0
        self.assertFalse(self.tick(s, f, 101.))
        self.assertTrue(self.tick(s, f, 125.1))

    def test_escape_cancels_wait(self):
        s, f = self.waiting()
        f.fleeing = True
        self.assertTrue(self.tick(s, f, 101.))
        f.fleeing = False
        self.assertTrue(self.tick(s, f, 102.))
        self.assertEqual([d["reason"] for k, d in self.events if k == "wait_end"], ["danger"])

    def test_other_nodes_and_old_metadata_do_not_wait(self):
        s, f = self.waiting()
        s.rest = None
        f.history.confirmed.add(2)
        s._log_confirmed(f, {1}, 100.)
        self.assertTrue(self.tick(s, f, 100.1))
        self.assertEqual(Mission({1: "breaker_1"}).waits, {})

    def test_bad_wait_is_rejected(self):
        route = session_for(None).route
        route.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        route.nodes[1].tap = "e"
        def load(waits):
            (route.folder / "west_arcade.json").write_text(json.dumps({"nodes": {"1": "breaker_1"}, "waits": waits}))
            return Mission.load(route)
        self.assertEqual(load({"1": 25}).waits, {1: 25.})
        for bad in ({"2": 25}, {"1": 0}, {"1": 61}, {"1": "x"}, {"1": True}, {"1": float("nan")}, [1]):
            with self.subTest(bad), self.assertRaises(ValueError):
                load(bad)

    def test_route_end_is_not_mission_completion(self):
        s = session_for(None)
        self.addCleanup(s.close)
        s.mission = self.m
        self.activate(1)
        self.activate(2)
        events = []
        s._log = lambda kind, **kw: events.append((kind, kw))
        s.follower.done = True
        with patch.object(s.follower, "step", return_value=play.Command()):
            self.assertFalse(s.step())
        end = dict(events)["route_end"]
        self.assertTrue(end["done"])
        self.assertEqual(end["mission"]["breakers"], 2)
        self.assertFalse(end["mission"]["complete"])

    def test_real_banner_and_separate_completion_screen(self):
        import cv2
        import numpy as np
        s = session_for(None)
        self.addCleanup(s.close)
        s.mission = self.m
        s.eyes = None
        gray = np.full((360, 576), 50, np.uint8)
        frame = np.empty((720, 1152, 3), np.uint8)
        s.window.grab = lambda: frame
        def display():
            frame[:] = cv2.resize(gray, (1152, 720), interpolation=cv2.INTER_NEAREST)[:, :, None]
        template = s.observer.done_template
        h, w = template.shape
        self.m.template = np.random.default_rng(42).integers(0, 256, (25, 50), np.uint8)
        for node in range(1, 5):
            s.route.nodes[node].tap = "e"
            gray.fill(50)
            display()
            def press(image, now):
                s.follower.gray = image
                return s.follower._press(node, now)
            with patch.object(s.follower, "step", side_effect=press):
                s.step()
            self.assertEqual(self.m.pending[0], node)
            gray[78:78+h, 227:227+w] = cv2.add(gray[78:78+h, 227:227+w], template)
            display()
            s.step()
            self.assertIsNone(self.m.pending)
        self.assertTrue(self.m.final)
        self.assertFalse(self.m.complete)
        gray.fill(50)
        display()
        s.step()
        gray[100:125, 100:150] = self.m.template
        display()
        s.step()
        self.assertTrue(self.m.complete)

    def test_non_fnaf_does_not_read_metadata(self):
        from dataclasses import replace
        s = session_for(None)
        self.addCleanup(s.close)
        with patch.object(Mission, "load", side_effect=AssertionError):
            alt = play.Session(replace(s.profile, name="other"), s.window, s.hands,
                               lambda *a, **k: None, route=s.route, offline=True)
            self.addCleanup(alt.close)
            self.assertIsNone(alt.mission)
