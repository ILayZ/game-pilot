import unittest

import cv2
import numpy as np

from bot.motor import SETTLE, Command, Motor
from bot.policy import Action, Do, Turn
from bot.reflex import ReflexObserver, playing
from bot.profile import load

FNAF = load('fnaf')

RNG = np.random.default_rng(0)


def scene():
    return RNG.integers(0, 200, (720, 1152, 3), np.uint8)


class Screens(unittest.TestCase):
    def test_screens_without_the_game(self):
        black = np.zeros((720, 1152, 3), np.uint8)
        static = np.repeat(RNG.integers(80, 180, (720, 1152, 1), np.uint8), 3, 2)
        watch = scene()
        watch[:40] = (55, 48, 27)
        for name, image in (("black", black), ("static", static), ("watch", watch)):
            with self.subTest(name):
                self.assertFalse(playing(image, FNAF.menu_bar))
        self.assertTrue(playing(scene()))


class HidePrompt(unittest.TestCase):
    def test_found_only_when_drawn_and_at_any_size(self):
        observer, image = ReflexObserver(FNAF), scene() // 2
        self.assertFalse(observer.observe(image, 0, False).hide_prompt)
        image[480:508, 583:712][observer.template > 0] = 255
        self.assertTrue(observer.observe(image, 1, False).hide_prompt)
        self.assertTrue(observer.observe(cv2.resize(image, (1728, 1080)), 2, False).hide_prompt)


class UsePrompt(unittest.TestCase):
    def test_key_icon_is_found_and_hide_prompt_is_not_a_button(self):
        observer, image = ReflexObserver(FNAF), scene() // 2
        self.assertIsNone(observer.observe(image, 0, False).use_since)
        h, w = observer.use_template.shape
        image[480:480 + h, 521:521 + w] = observer.use_template[..., None]
        self.assertEqual(observer.observe(image, 1, False).use_since, 1)
        self.assertEqual(observer.observe(image, 2, False).use_since, 1)
        image[480:508, 583:712][observer.template > 0] = 255
        self.assertIsNone(observer.observe(image, 3, False).use_since)


class Stuck(unittest.TestCase):
    def run_for(self, images, walking=True):
        observer = ReflexObserver(FNAF)
        return [observer.observe(im, i / 10, walking).stuck_since for i, im in enumerate(images)]

    def test_same_picture_while_walking(self):
        wall = scene()
        seen = self.run_for([wall] * 40)
        self.assertIsNone(seen[10])
        self.assertGreaterEqual(len({s for s in seen if s}), 2)   # упёрлись надолго: событие повторяется

    def test_flickering_light_at_a_wall_is_still_stuck(self):
        wall = scene()
        self.assertTrue(any(self.run_for([cv2.convertScaleAbs(wall, alpha=0.85 + 0.05 * (i % 4)) for i in range(40)])))

    def test_turning_does_not_erase_the_event(self):
        observer, wall = ReflexObserver(FNAF), scene()
        for i in range(17):
            stuck = observer.observe(wall, i / 10, True).stuck_since
        self.assertIsNotNone(stuck)
        self.assertEqual(observer.observe(wall, 1.7, False).stuck_since, stuck)

    def test_moving_or_standing_is_not_stuck(self):
        room = cv2.resize(RNG.integers(0, 200, (18, 29, 3), np.uint8), (1152, 720))
        self.assertFalse(any(self.run_for([np.roll(room, i * 30, axis=1) for i in range(40)])))
        self.assertFalse(any(self.run_for([scene()] * 40, walking=False)))


class MotorTest(unittest.TestCase):
    def run_steps(self, motor, action, start, steps):
        return [motor.step(action, start + i / 20) for i in range(steps)]

    def test_turn_happens_once_then_runs(self):
        motor, action = Motor(FNAF), Action(Do.FLEE, Turn.AROUND, 5)
        steps = self.run_steps(motor, action, 5, 40)
        self.assertAlmostEqual(sum(s.turn for s in steps), 180)
        self.assertEqual(steps[1].hold, frozenset())
        self.assertEqual(steps[-1], Command(frozenset({"w", "shift"})))
        self.assertAlmostEqual(sum(s.turn for s in self.run_steps(motor, Action(Do.FLEE, Turn.LEFT, 9), 9, 40)), -45)

    def test_turn_is_counted_from_the_heading_of_the_frame(self):
        motor = Motor(FNAF)
        self.run_steps(motor, Action(Do.EXPLORE, Turn.NONE, 0), 0, 20)          # кадр снят в 0.9
        self.run_steps(motor, Action(Do.EXPLORE, Turn.RIGHT, 1), 1, 20)         # потом повернули на 45
        steps = self.run_steps(motor, Action(Do.EXPLORE, Turn.LEFT, 0.9), 2, 20)
        self.assertAlmostEqual(sum(s.turn for s in steps), -90)
        steps = self.run_steps(motor, Action(Do.EXPLORE, Turn.NONE, 0.9), 3, 20)  # «прямо» на том же кадре
        self.assertAlmostEqual(sum(s.turn for s in steps), 45)

    def test_wait_releases_everything(self):
        motor = Motor(FNAF)
        motor.step(Action(Do.EXPLORE, Turn.NONE, 0), 0)
        self.assertEqual(motor.step(Action(Do.WAIT), 0.1), Command())

    def test_e_is_held_long_enough(self):
        motor = Motor(FNAF)
        self.assertEqual(motor.step(Action(Do.HIDE, basis=8), 9).tap, "e")
        self.assertEqual(motor.step(Action(Do.FLEE), 9.2).hold, {"e"})
        self.assertEqual(motor.step(Action(Do.FLEE), 9.5).hold, {"w", "shift"})

    def test_tap_waits_for_newer_evidence(self):
        motor = Motor(FNAF)
        self.assertEqual(motor.step(Action(Do.OPEN_WATCH, basis=8), 9).tap, "tab")
        self.assertIsNone(motor.step(Action(Do.OPEN_WATCH, basis=8), 9.1).tap)
        self.assertIsNone(motor.step(Action(Do.OPEN_WATCH, basis=9 + SETTLE - 0.1), 11).tap)  # кадр снят до открытия
        self.assertEqual(motor.step(Action(Do.CLOSE_WATCH, basis=12), 13).tap, "tab")


if __name__ == "__main__":
    unittest.main()
