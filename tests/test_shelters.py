"""GP-19: local, route-bound remembered shelters; no recording or network."""
import tempfile
import unittest
from pathlib import Path

from bot.hiding import ShelterMemory
from bot.route import Fix
from bot.state import Reflex
from tests import test_hiding
from tests.encounters import enemy
from tests.test_flee import follower


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.f = follower(place=20)
        self.f.route.folder = Path(self.temp.name)
        self.f.route.signature = "route-a"
        self.events = []
        self.log = lambda kind, **data: self.events.append((kind, data))

    def memory(self):
        return ShelterMemory(self.f.route, None, self.log)

    def test_only_stable_strong_live_match_is_remembered_across_sessions(self):
        m = self.memory()
        m.observe(1, Fix(12, 14, 0, 1), True)
        m.observe(1.2, Fix(12, 14, 0, 1), True)
        m.observe(2, Fix(12, 35, 0, 1), True)
        m.observe(2.2, Fix(12, 35, 0, 1), False)
        self.assertEqual(m.nodes, set())
        m.observe(3, Fix(12, 35, 0, 1), True)
        m.observe(3.2, Fix(13, 35, 0, 1), True)
        self.assertEqual(m.nodes, {13})
        self.assertEqual(self.memory().nodes, {13})
        self.f.route.signature = "route-b"
        self.assertEqual(self.memory().nodes, set())

    def test_reject_distant_forward_or_discontinuous_targets(self):
        m = self.memory()
        m.nodes.update((0, 15, 21))
        f = self.f
        f.fix = Fix(20, 35, 0, 1)
        f.seen_at = 9.9
        m.observe(9.9, f.fix, False)
        f.flee(10)
        m.begin_escape(f, 10)
        self.assertEqual(m.target, 15)
        f.route.nodes[17].heading = 90
        m.observe(9.9, f.fix, False)
        m.begin_escape(f, 10)
        self.assertIsNone(m.target)
        f.route.nodes[17].heading = 0
        f.fix = Fix(20, 15, 0, 1)
        m.observe(9.9, f.fix, False)
        m.begin_escape(f, 10)
        self.assertIsNone(m.target)
        f.fix = Fix(20, 35, 0, 1)
        f.off_route = True
        m.observe(9.9, f.fix, False)
        m.begin_escape(f, 10)
        self.assertIsNone(m.target)

    def test_nearby_target_does_not_brake_during_visible_or_unknown_threat(self):
        m = self.memory()
        m.nodes.add(15)
        f = self.f
        f.fix, f.seen_at = Fix(20, 35, 0, 1), 9.9
        m.observe(9.9, f.fix, False)
        f.flee(10)
        m.begin_escape(f, 10)
        f.turning_away = False
        f.place = 16
        self.assertIsNone(m.seek(f, 11., Reflex(11.), True))
        self.assertIsNone(m.target)
        m.target = 15
        self.assertIsNone(m.seek(f, 11., Reflex(11.), None))
        self.assertIsNone(m.target)

    def test_stale_localization_never_starts_target(self):
        m = self.memory()
        m.nodes.add(15)
        self.f.fix, self.f.seen_at = Fix(20, 35, 0, 1), 9.9
        m.observe(9., self.f.fix, False)  # f.seen_at alone is insufficient
        self.f.flee(10)
        m.begin_escape(self.f, 10)
        self.assertIsNone(m.target)

    def test_two_taught_prompt_frames_seed_candidate_not_single(self):
        import cv2
        import numpy as np
        from bot.reflex import ReflexObserver
        from bot.profile import load
        observer = ReflexObserver(load("fnaf"))
        x0, y0, _, _ = observer.area
        blank = np.full((720, 1152), 25, np.uint8)
        image = blank.copy()
        h, w = observer.template.shape
        image[y0+4:y0+4+h, x0+4:x0+4+w] = observer.template
        for i in (0, 12, 13):
            self.f.route.nodes[i].image = cv2.resize(image, (576, 360), interpolation=cv2.INTER_AREA)
        self.f.route.nodes[1].image = cv2.resize(blank, (576, 360), interpolation=cv2.INTER_AREA)
        self.assertEqual(ShelterMemory(self.f.route, observer, self.log).nodes, {13})


class ShelterIntegration(unittest.TestCase):
    # Reuse the real _follow entry point, but do not inherit all base tests.
    tick = test_hiding.HidingTest.tick

    def setUp(self):
        test_hiding.HidingTest.setUp(self)
        self.session.shelters = ShelterMemory(self.f.route, None, self.session.log)

    def begin_seek(self):
        self.session.shelters.nodes.add(15)
        self.f.fix, self.f.seen_at = Fix(20, 35, 0, 1), 9.9
        self.session.shelters.observe(9.9, self.f.fix, False)
        self.tick(10, enemies=enemy())
        self.assertEqual(self.session.shelters.target, 15)
        self.f.turning_away, self.f.place = False, 16

    def test_target_reacquires_prompt_then_same_hold_and_no_route_press(self):
        self.begin_seek()
        self.f.history.pending.add(20)
        self.assertEqual(self.tick(10.2)[1], set())
        self.assertEqual(self.tick(10.4, hide=True)[1], set())
        self.assertEqual(self.tick(10.6, hide=True)[1], {"e"})
        self.tick(11.1, exit=True)
        self.tick(11.3, exit=True)
        self.assertEqual(self.session.hiding.phase, "hidden")
        self.assertEqual(self.f.history.pending, {20})
        self.assertIsNone(self.session.shelters.target)

    def test_target_without_prompt_resumes_original_escape_bounded(self):
        self.begin_seek()
        self.tick(10.2)
        for t in (10.4, 10.6, 11., 11.5, 12., 12.5):
            _, keys = self.tick(t)
            self.assertNotIn("e", keys)
        self.assertIsNone(self.session.shelters.target)
        self.assertTrue(self.f.fleeing)
        self.assertIn("hide_target_failed", [k for k, _ in self.events])
