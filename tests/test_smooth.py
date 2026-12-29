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

    def test_cannot_look_past_tap_wait_or_sharp_node(self):
        for barrier in ("tap", "wait", "sharp"):
            with self.subTest(barrier=barrier):
                f = self.follower([0., 8., 10., 12.])
                n = f.route.nodes[1]
                if barrier == "tap":
                    n.tap = "e"
                elif barrier == "wait":
                    n.after = 2.
                else:
                    n.heading = 90.
                self.assertEqual(f._target_heading(0), 0.)
        f = self.follower([0., 8., 10., 12.])
        self.assertAlmostEqual(f._target_heading(0), 6.)

    def test_small_taught_turns_on_the_spot_do_not_add_standing(self):
        """29.12: плавный режим ждал на каждом стоячем узле точности 3 градуса и стоял вдвое дольше обычного."""
        walk, stand = frozenset({"w", "shift"}), frozenset()
        nodes, heading = [], 0.
        for turn in (24., -20., 30., -24., 10., -30.):
            nodes += [Node(walk, heading) for _ in range(5)] + [Node(stand, heading + turn / 2)]
            heading += turn
        nodes += [Node(walk, heading) for _ in range(5)]

        def standing(smooth):
            f = self.follower([0.], smooth=smooth)
            f.route.nodes, f.heading = nodes, 0.
            f._waits_for_dark = lambda *a: False
            frame, still = np.full((360, 576), 90, np.uint8), 0
            for tick in range(1000):
                if f.place >= len(nodes) - 3:
                    return still
                f.seen_at = tick * .05
                still += "w" not in f.step(frame, tick * .05).hold
            self.fail("не дошёл до конца")

        self.assertLessEqual(standing(True), standing(False) * 1.6)

    def test_walks_out_of_a_turn_but_not_next_to_a_tap(self):
        f = self.follower([0.] * 6)
        self.assertTrue(f._may_walk(18., 0))
        self.assertFalse(f._may_walk(22., 0))
        f.route.nodes[2].tap = "e"
        self.assertFalse(f._may_walk(18., 0))
        self.assertFalse(self.follower([0.] * 6, smooth=False)._may_walk(18., 0))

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


class SmoothDispatch(unittest.TestCase):
    def test_fragment_sum_and_fractional_rest_both_signs(self):
        from bot.game import Hands
        from tests.test_game import Fake
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                backend = Fake()
                hands = Hands(backend, lambda: True, 2.3)
                for _ in range(10):
                    self.assertTrue(hands.apply(Command(turn=sign * 6.6, smooth=True),
                                                until=0))
                self.assertEqual(sum(backend.sent), round(10 * sign * 6.6 * 2.3))
                self.assertLess(max(map(abs, backend.sent)), 15)

    def test_focus_loss_releases_and_accounts_only_sent_part(self):
        import play
        from bot.game import Hands
        from bot.profile import load
        from tests.test_game import Fake
        from tests.test_play import Window
        window, backend = Window(), Fake()
        def move(dx):
            backend.sent.append(dx)
            window.front = False
        backend.move = move
        hands = Hands(backend, window.focused, 2.)
        session = play.Session(load("fnaf"), window, hands, lambda *a, **k: None, smooth=True)
        f = SmoothAcceleration().make_follower()
        f.heading, f.turns = 12., [(None, 12.)]
        session.follower = f
        result = session._dispatch(Command(frozenset({"w"}), turn=12., smooth=True),
                                   route_follower=f)
        self.assertFalse(result)
        moves = [x for x in backend.sent if isinstance(x, int)]
        self.assertEqual(len(moves), 1)
        self.assertEqual(hands.down, set())
        self.assertAlmostEqual(session.yaw, sum(moves) / 2)
        self.assertAlmostEqual(f.heading, session.yaw)
        self.assertAlmostEqual(sum(delta for _,delta in f.turns), session.yaw)

    def test_pacing_consumes_only_remaining_tick_budget(self):
        from bot.game import Hands, MOUSE_INTERVAL
        from tests.test_game import Fake
        clock = [1.]
        sent_at = []
        backend = Fake()
        backend.move = lambda dx: sent_at.append((clock[0], dx))
        def sleep(seconds):
            clock[0] += seconds
        hands = Hands(backend, lambda: True, 2.)
        with (mock.patch("bot.game.time.monotonic", lambda: clock[0]),
              mock.patch("bot.game.time.sleep", sleep)):
            hands.apply(Command(turn=20., smooth=True), until=1.016)
        self.assertEqual(sum(dx for _,dx in sent_at), 40)
        self.assertGreater(len(sent_at), 1)
        self.assertLessEqual(sent_at[-1][0], 1.016 + 1e-8)
        self.assertLessEqual(max(b[0]-a[0] for a,b in zip(sent_at,sent_at[1:])),
                             MOUSE_INTERVAL+1e-8)

    def test_motion_stats_report_actual_stops_and_idle_turn(self):
        import play
        stats = play.MotionStats()
        stats.record(0., {"w"}, 2.)
        stats.record(.05, set(), 1.)
        stats.record(.10, set(), 0.)
        self.assertEqual(stats.report(), dict(standing_turn_seconds=.05,
                                              w_stops=1,
                                              max_turn_speed_change_deg_s=40.))
        stats.reset_tick()
        stats.record(100., set(), 1.)
        self.assertEqual(stats.report()["standing_turn_seconds"], .1)

    def test_unfragmented_command_preserves_old_mouse_chunks(self):
        from bot.game import Hands
        from tests.test_game import Fake
        backend = Fake()
        hands = Hands(backend, lambda: True, 2.)
        hands.apply(Command(turn=130.2))
        self.assertEqual(backend.sent, [200, 60])
        self.assertAlmostEqual(hands.last_turn, 130.)


class SmoothDefault(unittest.TestCase):
    def test_on_with_a_route_unless_switched_off(self):
        import play
        self.assertIs(play.smooth_mode(None, "routes/x"), True)
        self.assertIs(play.smooth_mode(None, None), False)
        self.assertIs(play.smooth_mode(None, "routes/x", turn_test=True), False)
        self.assertIs(play.smooth_mode(False, "routes/x"), False)
        self.assertIs(play.smooth_mode(True, "routes/x"), True)

    def test_wrong_flags_give_a_message_not_a_crash(self):
        import contextlib, io, play
        err = io.StringIO()
        with mock.patch("sys.argv", ["play.py", "--smooth", "--offline"]), contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            play.main()
        self.assertIn("--smooth требует --route", err.getvalue())
