import json
import unittest

from bot.motor import Motor
from bot.policy import Do, decide
from bot.profile import load
from bot.state import BotState, Scene, View
from bot.strategist import angle, parse


def answer(**extra):
    return json.dumps({"scene": "play", "threat": "none", "near": False, "open": "center", **extra})


class AimTest(unittest.TestCase):
    def test_angle_uses_perspective(self):
        self.assertAlmostEqual(angle(500, 90), 0)
        self.assertAlmostEqual(angle(1000, 90), 45)
        self.assertAlmostEqual(angle(833.33, 90), 33.7, 1)

    def test_point_becomes_an_exact_turn(self):
        view = parse(answer(point=[480, 620, 5], place=2), 0)
        self.assertEqual((view.place, round(view.aim, 1)), (2, 13.5))
        action, motor = decide(BotState().see(view), 0.1), Motor(load("fnaf"))
        self.assertEqual(action.do, Do.EXPLORE)
        turned = sum(motor.step(action, i / 20).turn for i in range(2, 30))
        self.assertAlmostEqual(turned, view.aim)

    def test_no_point_means_look_around(self):
        self.assertEqual(decide(BotState().see(parse(answer(point=None), 0)), 0.1).do, Do.SCAN)
        self.assertIsNotNone(parse(answer(point="bad"), 0).open_side)      # непонятная точка: остаётся open

    def test_places_are_remembered_until_game_over(self):
        state = BotState()
        for t, place in enumerate((1, 1, 2, 2, 8, None, 3, 3)):
            state = state.see(View(t, Scene.PLAY, place=place))
        self.assertEqual(state.places, (1, 2, 3))
        self.assertEqual(state.see(View(19, Scene.GAMEOVER)).places, ())


if __name__ == "__main__":
    unittest.main()
