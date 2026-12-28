import unittest
from types import SimpleNamespace

import numpy as np

from bot.route import CALM, FLEE, Fix, Follower, Node

GRAY = np.full((360, 576), 50, np.uint8)
RUN = frozenset({"w", "shift"})


def follower(place=20, headings=None, start=0):
    nodes = [Node(RUN, h) for h in (headings or [0] * 40)]
    f = Follower(SimpleNamespace(nodes=nodes), start=start)
    f.place, f.heading, f.at = float(place), float(nodes[place].heading), 0.0
    return f


def play(f, seconds, now=0.0, moving=False):
    wall = np.tile((np.arange(576) % 80 < 40).astype(np.uint8) * 160, (360, 1))
    out = []
    while now < seconds:
        now += .05
        frame = np.roll(wall, 30 * len(out), axis=1) if moving else GRAY
        out.append(f.step(frame, now) if f.fleeing else None)
    return out


class FleeTest(unittest.TestCase):
    def test_turns_round_then_runs_back(self):
        f = follower()
        self.assertTrue(f.flee(0.0))
        commands = play(f, FLEE - .1, moving=True)
        self.assertEqual(commands[0].hold, {"s"})
        self.assertEqual(commands[-1].hold, RUN)
        self.assertAlmostEqual(abs(sum(c.turn for c in commands)), 180, delta=1)
        self.assertLess(f.place, 5)

    def test_immediate_escape_at_start_and_mid_route(self):
        for place in (0, 20):
            for angle, side in ((-25, "d"), (0, "s"), (25, "a")):
                with self.subTest(place=place, angle=angle):
                    f = follower(place=place)
                    f.at = None
                    self.assertTrue(f.flee(0, angle))
                    first = f.step(GRAY, 0)
                    self.assertIn(side, first.hold)
                    for i in range(1, 21):
                        before = abs(f.heading)
                        cmd = f.step(GRAY, i * .05)
                        if before < 140:
                            self.assertNotIn("w", cmd.hold)
                        self.assertGreaterEqual(f.place, f.start)

    def test_search_is_interrupted_even_if_route_heading_is_opposite(self):
        f = follower()
        f.search, f.left, f.heading = 3, 25, 180
        self.assertTrue(f.flee(0))
        self.assertFalse(f.search)
        self.assertEqual(f.left, 0)
        self.assertIn("s", f.step(GRAY, .05).hold)
        commands = play(f, FLEE - .1, now=.05)
        self.assertTrue(any("w" in c.hold for c in commands))
        self.assertAlmostEqual(f.heading, 0)
        self.assertEqual(f.place, 20)
        self.assertFalse(commands[-1].hold)

    def test_button_seen_before_the_shown_turn_is_not_pressed_yet(self):
        # 28.12: нажал от входа в подсобку, и дорога назад пошла не с того места (062640, 073143)
        f = follower()
        f.route.nodes[20] = Node(RUN, 0, "e")
        f.route.matcher = SimpleNamespace(prompted=lambda *_: True)
        f.press = {"e": .4}
        f.place, f.heading = 13.0, -171.0
        self.assertIsNone(f._reach(GRAY, 0, .05, 20))
        self.assertEqual(f.place, 13)
        f.place, f.heading = 17.0, -5.0
        self.assertIn("e", f._reach(GRAY, 1, .05, 20).hold)

    def test_visible_button_at_the_end_is_pressed_whatever_the_heading(self):
        f = follower()
        f.route.nodes[20] = Node(RUN, 0, "e")
        f.route.matcher = SimpleNamespace(prompted=lambda *_: True)
        f.press = {"e": .4}
        f.place, f.heading = 19.5, -171.0
        self.assertIn("e", f._reach(GRAY, 0, .05, 20).hold)

    def test_interrupted_key_stays_pending_through_recovery(self):
        f = follower()
        f.route.nodes[20] = Node(RUN, 0, "e")
        f.route.matcher = SimpleNamespace(prompted=lambda *_: True)
        f.press = {"e": .4}
        self.assertIn("e", f._reach(GRAY, 0, .05, 20).hold)
        self.assertTrue(f.flee(.1))
        self.assertEqual(f.next_tap(), 20)
        self.assertIn("s", f.step(GRAY, .1).hold)
        f.step(GRAY, FLEE + CALM + .2)
        f.route.matcher.features = lambda _: (None, True)
        f.route.match = lambda _, span: Fix(18, 30, 0, 1) if 18 in span else None
        for t in (.3, .4):
            f.step(GRAY, FLEE + CALM + t)
        self.assertEqual(f.next_tap(), 20)
        self.assertEqual(f.place, 18)

    def test_second_threat_while_lost_does_not_trust_the_route(self):
        f = follower()
        f.search = 3
        f.flee(0)
        play(f, FLEE + 1)
        self.assertTrue(f.flee(FLEE + 1))
        commands = play(f, 2 * FLEE, now=FLEE + 1)
        self.assertTrue(any("w" in c.hold for c in commands))
        self.assertEqual(f.place, 20)

    def test_interrupted_approach_starts_waiting_for_the_hint_again(self):
        f = follower()
        f.route.nodes[20] = Node(RUN, 0, "e")
        f.route.now = None
        f.route.matcher = SimpleNamespace(prompted=lambda *_: False, compare=lambda *_: None)
        f._reach(GRAY, 0, .05, 20)
        f.flee(1)
        self.assertNotIn("e", f._reach(GRAY, FLEE + CALM + 2, .05, 20).hold)

    def test_faces_the_enemy_while_waiting_then_searches(self):
        f = follower()
        f.flee(0.0)
        commands = play(f, FLEE + CALM - .2)
        self.assertEqual(commands[-1].hold, frozenset())
        self.assertAlmostEqual(f.heading % 360, 0, delta=1)
        f.step(GRAY, FLEE + CALM + .1)
        self.assertFalse(f.fleeing)
        self.assertTrue(f.search)

    def test_never_behind_the_start(self):
        f = follower(place=12, start=10)
        f.flee(0.0)
        play(f, FLEE, moving=True)
        self.assertEqual(f.place, 10)

    def test_can_run_again_while_waiting_but_not_while_running(self):
        f = follower()
        f.flee(0.0)
        self.assertFalse(f.flee(1.0))
        self.assertTrue(f.flee(FLEE + 1))


if __name__ == "__main__":
    unittest.main()
