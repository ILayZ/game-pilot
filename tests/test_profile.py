import unittest
from unittest import mock

import numpy as np

from bot.game import GameWindow
from bot.policy import Do, decide
from bot.profile import load, names
from bot.reflex import ReflexObserver
from bot.state import BotState, Reflex, Scene, Side, Threat, View


class Profiles(unittest.TestCase):
    def test_every_profile_works_with_the_local_checks(self):
        frame = np.random.default_rng(0).integers(0, 200, (720, 1152, 3), np.uint8)
        for name in names():
            with self.subTest(name):
                self.assertTrue(ReflexObserver(load(name)).observe(frame, 0, True).playing)

    def test_game_without_hiding_or_watch_only_moves(self):
        skills = frozenset(load("witcher3").taps)
        state = BotState().see(View(0, Scene.PLAY, Threat(Side.LEFT, True))).sense(Reflex(1, hide_prompt=True))
        self.assertEqual(decide(state, 1.1, skills).do, Do.FLEE)
        self.assertEqual(decide(BotState().see(View(0, Scene.GAMEOVER)), 1, skills).do, Do.WAIT)
        calm = BotState()
        for at in range(5):
            calm = calm.see(View(at, Scene.PLAY))
        self.assertEqual(decide(calm, 5, skills).do, Do.EXPLORE)
        self.assertEqual(decide(calm, 5).do, Do.OPEN_WATCH)      # а в FNAF открыл бы часы


class Cs2OnlyOffline(unittest.TestCase):
    def open(self, arguments):
        profile = load("cs2")
        process = mock.Mock(**{"name.return_value": "cs2.exe", "cmdline.return_value": ["cs2.exe", *arguments]})
        with mock.patch("psutil.Process", return_value=process), \
                mock.patch("win32gui.EnumWindows", lambda visit, _: visit(1, None)), \
                mock.patch("win32gui.IsWindowVisible", return_value=True), \
                mock.patch("win32gui.GetWindowText", return_value="Counter-Strike 2"), \
                mock.patch("win32process.GetWindowThreadProcessId", return_value=(1, 2)):
            return GameWindow(profile.processes, profile.title, profile.required_argument)

    def test_refuses_without_insecure(self):
        with self.assertRaises(SystemExit):
            self.open([])
        self.assertEqual(self.open(["-insecure"]).pid, 2)

    def test_stream_is_not_accepted(self):
        self.assertEqual(load("cs2").processes, ("cs2.exe",))


if __name__ == "__main__":
    unittest.main()
