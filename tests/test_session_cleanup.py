"""Жизненный цикл детектора без игры, Windows и весов сети."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import play
from bot.enemies import Watcher
from bot.profile import load


class SessionCleanup(unittest.TestCase):
    def setUp(self):
        self.workers = []
        self.profile = replace(load("fnaf"), enemies_model=Path(__file__))
        self.window, self.hands, self.log = Mock(), Mock(), Mock()
        self.window.focused.return_value = True
        self.enterContext(patch.object(play, "Detector"))
        self.enterContext(patch.object(play, "Watcher", side_effect=self.watch))
        self.join_route = self.enterContext(patch.object(play.Session, "_join_route"))

    def watch(self, detector):
        worker = Watcher(detector)
        self.workers.append(worker)
        self.addCleanup(worker.close)
        return worker

    def session(self):
        return play.Session(self.profile, self.window, self.hands, self.log, route=Mock())

    def run_loop(self, toggles, minutes=1, audio=False):
        # Сброс старых нажатий, затем по одному F9 и F8 на такт.
        keys = {0x77: iter([False] + [v for t in toggles for v in ([True, False] if t else [False])]),
                0x78: iter([False] * (len(toggles) + 1) + [True])}
        folder = self.enterContext(tempfile.TemporaryDirectory())
        with (patch("sys.argv", ["play", "--offline", "--route", "demo", "--minutes", str(minutes)] + (["--audio-cue"] if audio else [])),
              patch.object(play, "__file__", str(Path(folder) / "play.py")),
              patch.object(play, "load", return_value=self.profile),
              patch.object(play, "GameWindow", return_value=self.window),
              patch.object(play, "Route"), patch.object(play, "Matcher"),
              patch.object(play, "pressed", side_effect=lambda key: next(keys[key])),
              patch.object(play, "ctypes") as win, patch("builtins.print")):
            win.windll.user32.GetAsyncKeyState.return_value = 0
            play.main()

    def assert_stopped(self, count):
        self.assertEqual(len(self.workers), count)
        self.assertEqual(sum(w._thread.is_alive() for w in self.workers), 0)

    @patch.object(play.Session, "step", return_value=True)
    def test_five_f8_cycles(self, step):
        self.run_loop([True, True] * 5)
        self.assert_stopped(5)

    @patch.object(play.Session, "step", return_value=True)
    def test_f9_and_deadline(self, step):
        self.run_loop([True])
        self.assert_stopped(1)
        self.run_loop([True, False], minutes=-1)
        self.assert_stopped(2)

    def test_f8_transfers_only_the_current_attempt_history(self):
        history = object()

        def move(session):
            session.follower = Mock(history=history)
            return True

        with patch.object(play.Session, "step", move):
            self.run_loop([True, True, True])
            self.run_loop([True])
        self.assertEqual([call.args[1] for call in self.join_route.call_args_list],
                         [None, history, None])

    def test_game_over_starts_a_new_history(self):
        def die(session):
            session.follower = Mock(history=object())
            session.state = Mock(view=Mock(scene=play.Scene.GAMEOVER))
            return True

        with patch.object(play.Session, "step", die):
            self.run_loop([True, True, True])
        self.assertEqual([call.args[1] for call in self.join_route.call_args_list], [None, None])

    def test_focus_loss(self):
        self.window.focused.side_effect = [True, False]
        self.run_loop([True])
        self.assert_stopped(1)

    def test_failure_during_join(self):
        self.join_route.side_effect = RuntimeError("join")
        with self.assertRaisesRegex(RuntimeError, "join"):
            self.session()
        self.assert_stopped(0)

    def test_step_error(self):
        with patch.object(play.Session, "step", side_effect=RuntimeError("step")):
            with self.assertRaisesRegex(RuntimeError, "step"):
                self.run_loop([True])
        self.assert_stopped(1)

    def test_detector_failure(self):
        session = self.session()
        session.eyes.error = "broken"
        session._watch_enemies(None, 1)
        self.assertIsNone(session.eyes)
        self.assert_stopped(1)

    def test_release_before_join_and_timeout_logged_once(self):
        session = self.session()
        worker = session.eyes
        with (patch.object(worker._thread, "join", side_effect=lambda timeout: self.hands.release.assert_called()),
              patch.object(worker._thread, "is_alive", return_value=True)):
            session.close()
            session.close()
        self.log.assert_called_once_with("eyes_close_timeout")

    def test_audio_lifecycle(self):
        from tests.test_cue import Source
        from bot.cue import Listener

        workers = []

        def start(_):
            source = Source()
            worker = Listener(lambda: source)
            workers.append((worker, source))
            self.addCleanup(worker.close)
            return worker

        with patch.object(play, "Listener", side_effect=start):
            with patch.object(play.Session, "step", return_value=True):
                self.run_loop([True, True] * 3, audio=True)
                self.run_loop([True], audio=True)
            with patch.object(play.Session, "step", side_effect=RuntimeError("step")):
                with self.assertRaisesRegex(RuntimeError, "step"):
                    self.run_loop([True], audio=True)
            self.window.focused.side_effect = [True, False]
            self.run_loop([True], audio=True)
        self.assertEqual(len(workers), 6)
        for worker, source in workers:
            self.assertTrue(source.closed.is_set())
            self.assertFalse(worker.thread.is_alive())
