"""Synthetic GP-26 motion tests, no capture or Windows input."""
import unittest
from unittest import mock

import numpy as np

from bot.motor import Command
from bot.route import Follower, Node, TURN_SPEED


class SmoothAcceleration(unittest.TestCase):
    def make_follower(self, smooth=True):
        # Keep a fixed location and target to isolate the motor from SIFT noise.
        route = mock.Mock()
        route.nodes = [Node(frozenset({"w"}), 90.) for _ in range(10)]
        route.locate.return_value = None
        route.now = (None, object())
        route.matcher.prompts.return_value = False
        follower = Follower(route, start=0, smooth=smooth)
        follower._stuck = lambda now: False
        return follower

    def test_fixed_90_degree_target_accelerates_and_brakes(self):
        follower = self.make_follower()
        follower.heading = 0.
        dt = .05
        frame = np.full((360, 576), 20, np.uint8)
        commands = []
        for tick in range(30):
            # Keep localization logically fresh for the synthetic controller.
            follower.seen_at = tick * dt
            follower.place = 0.
            commands.append(follower.step(frame, tick * dt))
            self.assertLessEqual(follower.heading, 90. + 1e-8)
        speed = [0.] + [command.turn / dt for command in commands] + [0.]
        from bot.route import TURN_ACCEL
        self.assertAlmostEqual(follower.heading, 90., places=6)
        self.assertGreater(max(speed), speed[2])
        self.assertLessEqual(max(abs(b-a) for a,b in zip(speed, speed[1:])),
                             TURN_ACCEL * dt + 1e-6)

    def test_flee_interrupts_smoothed_turn_without_ramp(self):
        follower = self.make_follower()
        follower.heading = 0.
        frame = np.full((360, 576), 20, np.uint8)
        follower.step(frame, 0)
        first = follower.step(frame, .05)
        self.assertLess(abs(first.turn), TURN_SPEED * .05)
        self.assertTrue(follower.flee(.06))
        escaped = follower.step(frame, .1)
        self.assertAlmostEqual(abs(escaped.turn), TURN_SPEED * .05)
        self.assertFalse(escaped.smooth)

    def test_opt_out_preserves_regular_commands(self):
        follower = self.make_follower(False)
        follower.heading = 0.
        frame = np.full((360, 576), 20, np.uint8)
        self.assertEqual(follower.step(frame, 0), Command())
        self.assertEqual(follower.step(frame, .05), Command(turn=TURN_SPEED * .05))


class SmoothLookahead(unittest.TestCase):
    def follower(self, headings, *, smooth=True):
        f = SmoothAcceleration().make_follower(smooth)
        f.route.nodes = [Node(frozenset({"w"}), h) for h in headings]
        return f

    def test_cannot_look_past_stationary_tap_wait_or_sharp_node(self):
        for barrier in ("stationary", "tap", "wait", "sharp"):
            with self.subTest(barrier=barrier):
                f = self.follower([0., 8., 10., 12.])
                n = f.route.nodes[1]
                if barrier == "stationary":
                    n.hold = frozenset()
                elif barrier == "tap":
                    n.tap = "e"
                elif barrier == "wait":
                    n.after = 2.
                else:
                    n.heading = 90.
                self.assertEqual(f._target_heading(0), 0.)
        f = self.follower([0., 8., 10., 12.])
        self.assertAlmostEqual(f._target_heading(0), 6.)

    def test_synthetic_zigzag_has_fewer_reversals(self):
        # +/-10 deg bends with intervening straight nodes. The extra +/-20
        # edge is a sharp boundary and is deliberately not smoothed across.
        headings = [0., 10., 0., -10., 10., 0., -10., 0.] * 3

        def turns(smooth):
            f = self.follower(headings, smooth=smooth)
            frame = np.full((360, 576), 20, np.uint8)
            result = []
            for n in range(len(headings) - 2):
                at = n * .05
                f.place = n
                f.seen_at = at
                result.append(f.step(frame, at).turn)
            return result

        def reversals(rows):
            signs = [x > 0 for x in rows if abs(x) > 1e-8]
            return sum(a != b for a,b in zip(signs, signs[1:]))

        self.assertLess(reversals(turns(True)), reversals(turns(False)))
