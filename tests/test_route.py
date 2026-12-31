"""Маршрут на нарисованной панораме: камера поворачивает по командам Follower, картинка меняется честно."""
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from bot.route import SIZE, STEP, Follower, Matcher, Node, Route

PER_DEGREE = 8


def panorama():
    rng = np.random.default_rng(1)
    image = np.full((SIZE[1], 360 * PER_DEGREE), 40, np.uint8)
    for _ in range(250):
        x, y, r = rng.integers(0, image.shape[1]), rng.integers(0, SIZE[1]), int(rng.integers(5, 26))
        cv2.rectangle(image, (x, y), (x + r, y + int(rng.integers(5, 26))), int(rng.integers(60, 255)), -1)
    return image


PANORAMA = panorama()


def view(heading):
    """Кадр 90° в перспективе."""
    focal = SIZE[0] / 2
    angles = heading + np.degrees(np.arctan((np.arange(SIZE[0]) - focal) / focal))
    x = np.tile((angles % 360) * PER_DEGREE, (SIZE[1], 1)).astype(np.float32)
    y = np.tile(np.arange(SIZE[1])[:, None], (1, SIZE[0])).astype(np.float32)
    return cv2.remap(PANORAMA, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


class RouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        headings = [6 * i for i in range(11)]
        nodes = [Node(frozenset({"w"}), h, "e" if i == 9 else None, view(h)) for i, h in enumerate(headings)]
        Route.save(cls.folder.name, nodes)
        cls.route = Route(cls.folder.name, Matcher())

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def drive(self, follower, heading, seconds=15, dark=False):
        commands, now = [], 0.0
        while now < seconds and not (follower.done or follower.lost):
            frame = np.zeros(SIZE[::-1], np.uint8) if dark else view(heading)
            command = follower.step(frame, now, delay=0.0)
            heading += command.turn
            commands.append(command)
            now += 0.1
        return commands, heading, now

    def test_heading_error_has_the_right_sign_and_size(self):
        fix = self.route.locate(view(-10), 0, 0, 0)
        self.assertAlmostEqual(fix.error, 10, delta=1.5)

    def test_follows_to_the_end_and_presses_once(self):
        follower = Follower(self.route, {"e": 0.1}, start=0)
        commands, heading, now = self.drive(follower, 0)
        self.assertTrue(follower.done)
        self.assertAlmostEqual(heading, 60, delta=5)
        self.assertGreater(now, 6 * STEP)
        presses = [c.hold == {"e"} for c in commands]
        self.assertEqual(1, sum(b and not a for a, b in zip([False] + presses, presses)))
        self.assertFalse(commands[-1].hold)

    def test_slow_ticks_do_not_correct_the_same_error_twice(self):
        for dt in (0.05, 0.35):                  # обычный такт и такт в темноте
            follower, heading = Follower(self.route, {"e": 0.1}, start=0), -30.0
            sent, seen = [(-1.0, heading)], []   # (когда повернули на самом деле, куда смотрим)
            for i in range(int(4 / dt)):
                now = i * dt
                shown = [h for t, h in sent if t <= now - 0.17][-1]      # картинка опаздывает на 0,17 с
                command = follower.step(view(shown), now)
                heading += command.turn
                sent.append((now + 0.8 * dt, heading))                    # команда уходит в конце такта
                seen.append(heading - follower.heading)
            self.assertLess(max(map(abs, seen[int(2 / dt):])), 8, dt)

    def test_unknown_start_is_found_by_turning(self):
        follower = Follower(self.route)
        _, heading, _ = self.drive(follower, 200, seconds=30)
        self.assertTrue(follower.done)
        self.assertAlmostEqual(heading % 360, 60, delta=5)

    def test_stands_still_until_the_departure_time(self):
        with tempfile.TemporaryDirectory() as folder:
            Route.save(folder, [Node(frozenset({"w"}), 6 * i, None, view(6 * i), after=6.0 if i == 1 else 0.0) for i in range(8)])
            follower = Follower(Route(folder, Matcher()), start=0)
        follower.place, follower.heading = 3.0, 18.0                        # узел с ожиданием перескочили
        early = [follower.step(view(18), t / 10, delay=0.0) for t in range(60)]
        self.assertFalse(any(c.hold for c in early))
        self.assertTrue(follower.step(view(18), 6.1, delay=0.0).hold)

    def test_presses_only_when_the_hint_is_on_screen(self):
        def hinted(image):
            image = image.copy()
            image[230:260, 200:380] = 30
            return cv2.putText(image, "Press E", (215, 252), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)

        with tempfile.TemporaryDirectory() as folder:
            Route.save(folder, [Node(frozenset({"w"}), 6 * i, "e" if i == 6 else None,
                                     hinted(view(6 * i)) if i == 6 else view(6 * i)) for i in range(11)])
            route = Route(folder, Matcher(hint=(.35, .64, .66, .72)))
        for shown_at in (4.0, 100.0):               # подсказка появилась на 4-й секунде; не появилась совсем
            follower, heading, now, pressed = Follower(route, {"e": 0.1}, start=0), 0.0, 0.0, []
            while now < 25 and not (follower.done or follower.lost):
                frame = view(heading)
                command = follower.step(hinted(frame) if now >= shown_at and not pressed else frame, now, delay=0.0)
                heading += command.turn
                if "e" in command.hold:
                    pressed.append(now)
                now += 0.1
            self.assertTrue(follower.done)
            self.assertGreaterEqual(pressed[0], min(shown_at, 8.0))
            self.assertEqual(follower.blind_tap is not None, shown_at > 25)

    def test_departure_time_survives_saving(self):
        with tempfile.TemporaryDirectory() as folder:
            image = np.zeros(SIZE[::-1], np.uint8)
            Route.save(folder, [Node(frozenset("w"), 0.0, None, image, after=7.0 * i) for i in range(2)])
            nodes = Route(folder, self.route.matcher).nodes
        self.assertEqual([n.after for n in nodes], [0.0, 7.0])
        self.assertIsNone(nodes[1].side)

    def test_gives_up_when_nothing_matches(self):
        follower = Follower(self.route)
        with mock.patch("bot.route.WANDERS", 0):         # переходы на новое место проверяет test_wander
            commands, _, _ = self.drive(follower, 0, seconds=30, dark=True)
        self.assertTrue(follower.lost)
        self.assertFalse(any(c.hold - {"s"} for c in commands))      # только отходит от стены


if __name__ == "__main__":
    unittest.main()
