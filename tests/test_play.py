import time
import unittest
from unittest import mock

import numpy as np

import play
from bot.game import Hands
from bot.profile import load
from bot.state import Scene, Side, Threat, View
from bot.strategist import Look
from tests.test_game import Fake


class Window:
    def __init__(self):
        self.front, self.grabs = True, 0
        self.image = np.random.default_rng(0).integers(0, 200, (720, 1152, 3), np.uint8)

    def focused(self): return self.front

    def grab(self):
        self.grabs += 1
        return self.image


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.window, self.fake, self.asked = Window(), Fake(), []
        self.session = play.Session(load("fnaf"), self.window, Hands(self.fake, self.window.focused, 1.0), lambda *a, **k: None)

    def run_with(self, answer, steps=12):
        def look(image, at, prompt, objective, **_):
            self.asked.append(image.size)
            return answer(at)
        with mock.patch.object(play, "look", look):
            for _ in range(steps):
                self.session.step()
                time.sleep(0.02)

    def test_only_fresh_detections_start_directional_escape(self):
        from bot.enemies import Enemy
        enemy = Enemy("chica", .95, -25, .4, ())
        session = self.session
        session.eyes = mock.Mock(error=None, seen=(1., [enemy]))
        session.follower = mock.Mock(place=20.0)
        session._watch_enemies(self.window.image, 2.)
        session.follower.flee.assert_not_called()
        session.eyes.seen = (2., [enemy])
        session._watch_enemies(self.window.image, 2.05)
        session._watch_enemies(self.window.image, 2.10)
        session.follower.flee.assert_called_once_with(2.05, -25)

    def test_near_threat_makes_it_run_and_focus_loss_releases(self):
        self.run_with(lambda at: Look(0.1, View(at, Scene.PLAY, Threat(Side.LEFT, True))), steps=25)
        self.assertEqual(self.asked, [(1152, 720)])   # один запрос за 4 с
        self.assertEqual(self.session.hands.down, {"w", "shift"})
        self.assertGreater(sum(x for x in self.fake.sent if isinstance(x, int)), 0)   # враг слева, поворот вправо
        self.window.front, before = False, self.window.grabs
        self.assertFalse(self.session.step())
        self.assertEqual((self.session.hands.down, self.window.grabs), (set(), before))   # чужое окно не снято

    def test_button_interrupts_the_look_around_and_is_pressed(self):
        state = self.session.state.see(View(time.monotonic(), Scene.PLAY, open_side=None))
        self.session.state = state
        with mock.patch.object(play, "ask", lambda *a, **k: "{}"), mock.patch.object(play, "look", lambda *a, **k: Look(0, None)):
            self.session.step()
            self.assertIsNotNone(self.session.scan)
            icon = self.session.observer.use_template
            self.window.image = self.window.image.copy()
            self.window.image[480:480 + icon.shape[0], 521:521 + icon.shape[1]] = icon[..., None]
            for _ in range(12):
                time.sleep(0.05)
                self.session.step()
        self.assertIn(("e", True), self.fake.sent)
        self.assertIsNotNone(self.session.state.used_at)

    def test_does_not_waste_requests_on_the_same_picture(self):
        with mock.patch.object(play, "LOOK_EVERY", 0.03), mock.patch.object(play, "ask", lambda *a, **k: "{}"):
            self.run_with(lambda at: Look(0, View(at, Scene.OTHER)), steps=60)
        self.assertLessEqual(len(self.asked), 3)

    def test_stands_still_when_gemini_fails(self):
        self.run_with(lambda at: Look(5, None, "", "timeout"))
        self.assertEqual(self.fake.sent, [])


if __name__ == "__main__":
    unittest.main()
