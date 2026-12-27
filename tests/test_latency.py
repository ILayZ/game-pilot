import threading
import time
import unittest
from unittest.mock import Mock, patch

from bot.enemies import Watcher
from bot.latency import Cadence, Profile, RunWriter
from tests.benchmark_recorder import session_for


class TimingTest(unittest.TestCase):
    def test_schedule_no_drift_or_catchup_burst(self):
        for hz in (5, 10, 15):
            gate = Cadence(hz)
            self.assertEqual(sum(gate.due(100 + i * .05) for i in range(200)), hz * 10)
            self.assertTrue(gate.due(125.1))
            self.assertFalse(gate.due(125.1))

    def test_overload_keeps_latest(self):
        waiting, release, done = threading.Event(), threading.Event(), threading.Event()
        seen = []

        def look(image):
            seen.append(image)
            waiting.set()
            release.wait(2)
            if image == 99:
                done.set()
            return []

        stats = Profile(15, warmup=0)
        stats.tick(time.monotonic())
        worker = Watcher(Mock(look=look))
        worker.profile = stats
        try:
            worker.show(0, time.monotonic())
            self.assertTrue(waiting.wait(1))
            for i in range(1, 100):
                worker.show(i, time.monotonic())
            release.set()
            self.assertTrue(done.wait(2))
        finally:
            release.set()
            worker.close()
        self.assertEqual(seen, [0, 99])
        report = stats.report()
        self.assertEqual(report["counts"]["replaced"], 98)
        self.assertEqual(report["ms"]["inference"]["n"], 2)

    def test_blocked_jpeg_writer_is_bounded(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        waiting, release = threading.Event(), threading.Event()

        def slow(*args):
            waiting.set()
            release.wait(2)
            raise OSError("disk")

        with TemporaryDirectory() as root, patch("cv2.imencode", side_effect=slow):
            writer = RunWriter(Path(root) / "run.jsonl")
            try:
                self.assertIsNotNone(writer.save("first"))
                self.assertTrue(waiting.wait(1))
                self.assertTrue(any(writer.save(i) is None for i in range(10)))
            finally:
                release.set()
                self.assertTrue(writer.close())
            self.assertTrue(writer.errors)

    def test_profile_and_stale_result(self):
        session = session_for(None)
        self.addCleanup(session.close)
        session.profile_loop = stats = Profile(10, warmup=0)
        session.eyes.show = lambda *_: None
        session.eyes.seen = (time.monotonic() - 1, [])
        self.assertTrue(session.step())
        session.window.focused = lambda: False
        self.assertFalse(session.step())
        self.assertFalse(session.hands.down)
        report = stats.report()
        self.assertEqual(report["counts"]["stale"], 1)
        for stage in ("capture", "policy", "dispatch", "frame_age"):
            self.assertEqual(report["ms"][stage]["n"], 1)
        self.assertIsNone(report["ms"]["escape"]["p95"])

    def test_evasion_is_measured_only_on_dispatch(self):
        from tests.encounters import enemy
        session = session_for(None)
        self.addCleanup(session.close)
        session.profile_loop = stats = Profile(10, warmup=0)
        session.eyes.show = lambda *_: None
        session.eyes.seen = (time.monotonic(), enemy())
        self.assertTrue(session.step())
        self.assertTrue(session.step())
        self.assertEqual(stats.report()["ms"]["escape"]["n"], 1)
