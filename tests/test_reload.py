"""Reload tests with synthetic menu frames; never send input to the game."""
import sys
import unittest
from unittest import mock

import numpy as np

# reload.py imports the Windows cursor API at module import time.
try:
    import win32api
except ImportError:
    sys.modules["win32api"] = mock.Mock()
    try:
        import reload
    finally:
        del sys.modules["win32api"]
else:
    import reload

from bot.reflex import ReflexObserver


class ReloadGameOver(unittest.TestCase):
    def setUp(self):
        self.eyes = ReflexObserver(reload.PROFILE)
        self.drive = mock.Mock()
        self.window = self.drive.window
        self.window.grab.side_effect = lambda: self.image.copy()

    def screen(self, kind, highlighted=None):
        image = (np.random.default_rng(42).integers(0, 100, (720, 1152, 3), dtype=np.uint8)
                 if kind == "playing" else np.zeros((720, 1152, 3), np.uint8))
        if kind in ("over", "pause"):
            template = getattr(self.eyes, kind + "_template")
            x, y, _, _ = getattr(self.eyes, kind + "_area")
            h, w = template.shape
            image[y:y+h, x:x+w] = template[..., None]
        if highlighted is not None:
            y = reload.OVER[highlighted]
            image[y-2:y+2, 500:625] = 255
        return image

    def execute(self, *, hover_highlights=True):
        def hover(drive, x, y):
            if hover_highlights:
                for row in reload.OVER:
                    self.image[row-2:row+2, 500:625] = 0
                self.image[y-2:y+2, 500:625] = 255

        with (mock.patch.object(reload.Path, "exists", return_value=False),
              mock.patch.object(reload, "GameWindow", return_value=self.window),
              mock.patch.object(reload, "Drive", return_value=self.drive),
              mock.patch.object(reload.sys, "argv", ["reload.py"]),
              mock.patch.object(reload, "hover", side_effect=hover),
              mock.patch.object(reload.cv2, "imencode", return_value=(True, mock.Mock())),
              mock.patch.object(reload, "click") as click,
              mock.patch.object(reload, "arrive") as arrive,
              mock.patch.object(reload, "leave") as leave):
            try:
                reload.main()
            except SystemExit as exc:
                return click.call_args_list, arrive.call_count, leave.call_count, str(exc)
            return click.call_args_list, arrive.call_count, leave.call_count, None

    def test_game_over_with_each_initial_selection(self):
        for selected in (None, 0, 1):
            with self.subTest(selected=selected):
                self.image = self.screen("over", selected)
                self.assertTrue(self.eyes.over(self.image))
                calls, arrived, left, error = self.execute()
                self.assertEqual(error, None)
                self.assertEqual(calls, [mock.call(self.drive, 575, reload.OVER[0])])
                self.assertEqual((arrived, left), (1, 0))

    def test_no_retry_highlight_means_no_click(self):
        self.image = self.screen("over")
        calls, arrived, left, error = self.execute(hover_highlights=False)
        self.assertIn("ничего не нажато", error)
        self.assertEqual((calls, arrived, left), ([], 0, 0))

    def test_playing_frame_never_clicks_even_with_white_in_a_menu_position(self):
        for selected in (None, 0):
            with self.subTest(selected=selected):
                self.image = self.screen("playing", selected)
                calls, arrived, left, error = self.execute()
                self.assertIn("Игра не на паузе", error)
                self.assertEqual((calls, arrived, left), ([], 0, 0))

    def test_pause_follows_existing_menu_path(self):
        self.image = self.screen("pause")
        with (mock.patch.object(reload.Path, "exists", return_value=False),
              mock.patch.object(reload, "GameWindow", return_value=self.window),
              mock.patch.object(reload, "Drive", return_value=self.drive),
              mock.patch.object(reload.sys, "argv", ["reload.py"]),
              mock.patch.object(reload, "choose") as choose,
              mock.patch.object(reload, "arrive") as arrive,
              mock.patch.object(reload, "leave") as leave):
            reload.main()
            self.assertEqual(choose.call_args_list[0],
                             mock.call(self.drive, reload.PAUSE, 3, (420, 740)))
            leave.assert_called_once_with(self.drive)
            self.assertEqual(arrive.call_count, 1)
