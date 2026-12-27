"""GP-19: synthetic offline route escape; no game frames or network."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import play
from bot.game import Hands
from bot.profile import load
from bot.state import Reflex
from tests.encounters import DetectorFeed, enemy
from tests.test_flee import follower
from tests.test_game import Fake
from tests.test_play import Window


class HidingTest(unittest.TestCase):
    def setUp(self):
        self.window, self.sink, self.events = Window(), Fake(), []
        self.profile = replace(load("fnaf"), enemies_model=None)
        self.hands = Hands(self.sink, self.window.focused, 1)
        self.session = play.Session(self.profile, self.window, self.hands,
                                    lambda kind, **data: self.events.append((kind, data)),
                                    offline=True)
        self.f = self.session.follower = follower()
        self.session.eyes = DetectorFeed()
        self.addCleanup(self.session.close)

    def tick(self, t, hide=False, exit=False, enemies=(), playing=True):
        self.session.eyes.seen = (t, enemies)
        self.session.state = self.session.state.sense(
            Reflex(t, playing=playing, hide_prompt=hide, exit_prompt=exit))
        self.sink.sent.clear()
        with patch.object(self.session.observer, "over", return_value=False):
            active = self.session._follow(self.window.image, t)
        return active, set(self.hands.down)

    def test_escape_stable_prompt_enters_and_waits(self):
        self.tick(10, hide=True, enemies=enemy())
        self.assertEqual(self.tick(10.2, hide=True, enemies=enemy())[1], {"e"})
        self.assertEqual(self.tick(10.5, exit=True)[1], {"e"})
        self.assertEqual(self.tick(10.7, exit=True)[1], set())
        self.assertEqual(self.tick(11.0, exit=True)[1], set())
        self.assertIn("hide_entered", [k for k, _ in self.events])
        self.assertEqual(self.f.place, 20)
        self.assertFalse(any(isinstance(i, int) for i in self.sink.sent))
