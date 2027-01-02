"""Ввод проверок машины: без Windows и окон, всё поддельное."""
import unittest
from unittest import mock

import numpy as np

import preflight
import response_check
import windows_smoke
from bot.game import Hands


class World:
    """Поддельные окно, Drive и клавиатура. sent: что ушло в систему."""
    def __init__(self):
        self.front, self.sent, self.held, self.shift = True, [], set(), 0
        self.input = self

    def focused(self): return self.front
    def focus(self): self.front = True

    def grab(self):
        image = np.full((720, 1152, 3), 10 + 40 * (self.shift % 2), np.uint8)
        image[620:700, 500:600] = 255 if "w" in self.held else 16
        return image

    def key(self, name, pressed):
        self.sent.append((name, pressed))
        (self.held.add if pressed else self.held.discard)(name)

    def mouse(self, dx=0, dy=0, flags=1):
        self.sent.append(("mouse", dx))
        self.shift += 1

    def _send(self, kind, key): self.key("f9", not key.flags & 2)

    def check(self):
        if not self.front:
            raise SystemExit("фокус")


class Smoke(unittest.TestCase):
    def setUp(self):
        self.world, self.results = World(), {}
        for target in (windows_smoke.time, response_check.time):
            patch = mock.patch.object(target, "sleep")
            patch.start()
            self.addCleanup(patch.stop)

    def run_all(self, other=None, pressed=None):
        w = self.world

        def steal():
            w.front = False
            return mock.Mock(focused=lambda: True)
        windows_smoke.exercise(w, w, Hands(w, w.focused, 3.0), other or steal, pressed or (lambda: "f9" in w.held),
                               lambda name, ok, note="": self.results.update({name: bool(ok)}))

    def test_everything_passes_and_is_released(self):
        self.run_all()
        self.assertEqual((set(self.results.values()), len(self.results), self.world.held), ({True}, 5, set()))

    def test_w_is_released_when_other_window_fails(self):
        with self.assertRaises(OSError):
            self.run_all(other=mock.Mock(side_effect=OSError))
        self.assertEqual(self.world.held, set())

    def test_f9_is_released_when_waiting_fails(self):
        with self.assertRaises(OSError):
            self.run_all(pressed=mock.Mock(side_effect=OSError))
        self.assertEqual(self.world.held, set())

    def test_f9_is_not_sent_without_focus(self):
        self.world.front = False
        with self.assertRaises(SystemExit):
            windows_smoke.f9(self.world, lambda: True)
        self.assertEqual(self.world.sent, [])

    def test_focus_lost_while_grabbing_stops_the_turn(self):
        def grab():
            self.world.front = False
            return np.zeros((720, 1152, 3), np.uint8)
        with self.assertRaises(SystemExit):
            response_check.response(grab, lambda: response_check.turn(self.world, 0))
        self.assertEqual(self.world.sent, [])


class Observe(unittest.TestCase):
    def run_main(self, front, *flags):
        world = World()
        world.front = front
        world.focus = mock.Mock(side_effect=lambda: setattr(world, "front", True))
        profile = mock.Mock(pause_template=None, enemies_model=None, fov=90, overlay=(), messages=(), hint=None)
        with mock.patch("bot.game.GameWindow", return_value=world), mock.patch("bot.profile.load", return_value=profile), \
                mock.patch("drive.Drive", return_value=world), mock.patch.object(preflight.time, "sleep"), \
                mock.patch.object(preflight, "wait_focus", lambda w: w.focused()), \
                mock.patch.object(preflight, "check_start", return_value=(0, 50)), mock.patch.object(preflight, "measure", return_value=.05), \
                mock.patch.object(preflight.np, "fromfile", return_value=np.zeros(1, np.uint8)), mock.patch.object(preflight.cv2, "imdecode"), \
                mock.patch.object(preflight.cv2, "imencode", return_value=(True, mock.Mock())), mock.patch.object(preflight.Path, "mkdir"), \
                mock.patch("sys.argv", ["preflight.py", "--route", "r", *flags]), self.assertRaises(SystemExit) as end:
            preflight.main()
        return world, end.exception.code

    def test_without_control_nothing_is_sent_and_focus_is_not_taken(self):
        for front in (True, False):
            world, code = self.run_main(front)
            self.assertEqual(world.sent, [])
            world.focus.assert_not_called()
            self.assertEqual(bool(code), not front)

    def test_control_turns_the_camera(self):
        world, code = self.run_main(False, "--control")
        self.assertEqual(([m[0] for m in world.sent], code), (["mouse"] * 6, False))

    def test_wait_focus_gives_up(self):
        ticks = iter(range(100))
        self.assertFalse(preflight.wait_focus(mock.Mock(focused=lambda: False), 5, lambda: next(ticks), lambda s: None))


if __name__ == "__main__":
    unittest.main()
