import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bot.recorder import Recorder


class RecorderTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.now = 0
        self.rec = Recorder(self.root, clock=lambda: self.now)
        self.addCleanup(self.rec.close)
        self.image = np.full((72, 112, 3), 80, np.uint8)

    def record(self, count):
        for i in range(count):
            self.now = i / 20
            self.rec.capture(self.image)
            self.rec.event("command", hold=["w"])

    def read(self):
        self.assertTrue(self.rec.close())
        path, = self.root.glob("*/manifest.json")
        return path.parent, json.loads(path.read_text(encoding="utf-8"))

    def test_long_run(self):
        self.record(401)
        self.rec.trigger("lost")
        root, data = self.read()
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["reason"], "lost")
        frames = data["frames"]
        self.assertGreaterEqual(frames[-1]["t"] - frames[0]["t"], 10)
        self.assertGreaterEqual(frames[0]["t"], 8)
        self.assertTrue(all((root / f["file"]).is_file() for f in frames))
        self.assertEqual(data["events"][-1]["frame"], 401)
        self.assertEqual(data["events"][-1]["event"], "command")

    def test_short_run_and_reset(self):
        self.record(3)
        self.rec.trigger("manual")
        self.rec.reset()
        self.assertFalse(self.rec.frames)
        _, data = self.read()
        self.assertEqual(len(data["events"]), 6)
        self.assertEqual(data["events"][0]["frame"], 1)

    def test_slow_disk_does_not_block_control(self):
        entered, release = threading.Event(), threading.Event()
        def slow(*args):
            entered.set()
            release.wait(5)
        with patch.object(self.rec, "_write", side_effect=slow):
            try:
                self.record(2)
                self.rec.trigger("manual")
                self.assertTrue(entered.wait(2))
                self.assertTrue(self.rec.trigger("manual"))
                self.assertFalse(self.rec.trigger("manual"))
                self.assertEqual(self.rec.drops["bundles"], 1)
                self.assertFalse(self.rec.close(timeout=.01))
                self.assertTrue(self.rec.marker.exists())
            finally:
                release.set()
            self.assertTrue(self.rec.close())

    def test_capacity_and_gap_are_visible(self):
        self.record(1)
        for i in range(6000):
            self.rec.event("test")
        self.now = 1
        self.rec.capture(self.image)
        self.rec.trigger("game_over")
        _, data = self.read()
        self.assertGreater(data["drops"]["events"], 0)
        self.assertGreater(data["drops"]["samples"], 0)
        self.assertLessEqual(len(data["events"]), 4096)

    def test_disk_failure_leaves_partial_bundle(self):
        self.record(3)
        with patch("bot.recorder.cv2.imencode", side_effect=OSError("disk")):
            self.rec.trigger("interaction_failed")
            self.assertTrue(self.rec.close())
        self.assertTrue(self.rec.errors)
        self.assertTrue(list(self.root.glob("*.partial")))
        self.assertFalse(list(self.root.glob("*/manifest.json")))

    def test_route_to_dispatch_and_game_over(self):
        from tests.benchmark_recorder import session_for
        session = session_for(self.rec)
        self.addCleanup(session.close)
        self.assertTrue(session.step())
        session.observer.over = lambda image: True
        self.assertFalse(session.step())
        _, data = self.read()
        self.assertEqual(data["reason"], "game_over")
        events = {e["event"]: e for e in data["events"]}
        for kind in ("submit", "result", "route", "command", "dispatch"):
            self.assertEqual(events[kind]["frame"], 1)
        self.assertEqual(events["result"]["source_frame"], 1)
        self.assertEqual(events["result"]["candidates"][0]["rejected"], "class")
        self.assertEqual(events["route"]["fix"]["node"], 0)
        self.assertEqual(events["dispatch"]["down"], ["w"])
        self.assertFalse(events["key"]["pressed"])
        self.assertFalse(self.rec.marker.exists())

    def test_focus_lost_during_grab(self):
        from tests.benchmark_recorder import session_for
        session = session_for(self.rec)
        self.addCleanup(session.close)
        checks = iter([True, False])
        session.window.focused = lambda: next(checks)
        self.assertFalse(session.step())
        self.assertFalse(self.rec.frames)
        self.assertFalse(self.rec.events)
