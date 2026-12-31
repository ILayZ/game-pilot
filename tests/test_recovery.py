"""Возвращение после побега, без игры и записей."""
import unittest
from unittest import mock

import numpy as np

from bot.route import CALM, ENOUGH, FLEE, Follower, Matcher, Node, Route
from tests.test_flee import GRAY, RUN, follower
from tests.test_route import view


def setUpModule():
    """Здесь проверяется один поиск с места, без переходов на новое (они в test_wander)."""
    limit = mock.patch("bot.route.WANDERS", 0)
    limit.start()
    unittest.addModuleCleanup(limit.stop)

READY = FLEE + CALM


class RecoveryTest(unittest.TestCase):
    def test_wall_does_not_move_estimate(self):
        f = follower()
        f.flee(0)
        commands = [f.step(GRAY, i * .1) for i in range(1, 45)]
        self.assertEqual(f.place, 20)
        self.assertTrue(any(c.hold & {"a", "d"} for c in commands[10:]))

    def test_same_commands_without_escape(self):
        f = follower()
        f.route.locate = lambda *_: None
        f.route.now = (None, True)
        f.route.matcher = Matcher()
        self.assertEqual([(c.hold, c.turn) for c in (f.step(GRAY, i * .1) for i in range(1, 7))],
                         [(RUN, 0.)] * 6)
        self.assertAlmostEqual(f.place, 23)

    def scene(self, start=70, estimate=40, target=70):
        route = Route.__new__(Route)
        route.matcher = Matcher()
        self.image = view(15)
        features = route.matcher.features(self.image)
        empty = (np.empty((0, 2), np.float32), None)
        route.nodes = [Node(RUN, 0, features=features if i == target else empty) for i in range(120)]
        f = Follower(route, start=0)
        f.place = start
        f.flee(0)
        f.place = estimate
        f.step(GRAY, READY)
        return f

    def scan(self, f, image, start=READY):
        for i in range(1, 21):
            t = start + i * .1
            f.step(image, t)
            if not f.search:
                return t
        self.fail("no fix")

    def test_both_directions_and_continue(self):
        for estimate, actual in [(40, 70), (70, 40)]:
            f = self.scene(70, estimate, actual)
            t = self.scan(f, self.image)
            self.assertEqual(f.place, actual)
            self.assertGreaterEqual(f.fix.points, ENOUGH)
            self.assertEqual(f.step(self.image, t + .1).hold, RUN)

    def test_move_then_recognize(self):
        f = self.scene()
        moved = False
        for i in range(1, 301):
            cmd = f.step(self.image if moved else GRAY, READY + i * .1)
            if cmd.hold & {"w", "a", "d"}:
                moved = True
            if not f.search:
                break
        self.assertTrue(moved)
        self.assertFalse(f.lost or f.search)
        self.assertEqual(f.place, 70)

    def test_repeated_escape_remembers_first_origin(self):
        f = self.scene(100, 25, 100)
        f.step(self.image, READY + .1)
        self.assertTrue(f.flee(READY + .2, 20))
        self.assertIn("a", f.step(GRAY, READY + .2).hold)
        f.step(GRAY, 2*READY + .3)
        self.scan(f, self.image, 2*READY + .3)
        self.assertEqual(f.place, 100)

    def test_never_skip_pending_button_or_accept_weak_fix(self):
        f = self.scene()
        f.route.nodes[60].tap = "e"
        f.history.pending.add(60)
        f.route.matcher.compare = lambda *_: (ENOUGH - 1, 0, 1)
        for i in range(1, 12):
            f.step(self.image, READY + i * .1)
        self.assertTrue(f.search)
        del f.route.matcher.compare
        for i in range(12, 31):
            f.step(self.image, READY + i * .1)
        self.assertTrue(f.search)
        self.assertEqual(f.next_tap(), 60)
        self.assertEqual(f.history.pending, {60})

    def test_deadline_and_release_even_on_slow_ticks(self):
        from bot.game import Hands
        from tests.test_game import Fake
        hands = Hands(Fake(), lambda: True, 1.)
        f = self.scene()
        for i in range(1, 82):
            cmd = f.step(GRAY, READY + i * .4)
            hands.apply(cmd)
            if f.lost:
                break
        self.assertTrue(f.lost)
        self.assertFalse(hands.down)
        self.assertFalse(f.done)

    def test_scans_every_node_once_and_reuses_one_view(self):
        from unittest.mock import Mock
        from bot.route import RECOVERY_BATCH
        f = self.scene(90, 30, 75)
        matcher = f.route.matcher
        matcher.features = Mock(wraps=matcher.features)
        f.route.match = Mock(wraps=f.route.match)
        self.scan(f, self.image)
        matcher.features.assert_called_once()
        batches = [c.args[1] for c in f.route.match.call_args_list]
        self.assertLessEqual(max(map(len, batches)), RECOVERY_BATCH)
        self.assertEqual([i for batch in batches for i in batch], list(range(120)))

    def test_returns_to_more_detailed_view_before_moving(self):
        f = self.scene()
        f.route.matcher.features = lambda _: (None, None)
        for i in range(1, 150):
            image = self.image if abs(f.heading - 80) < 1 else GRAY
            cmd = f.step(image, READY + i * .1)
            if cmd.hold:
                self.assertEqual(cmd.hold, {"w"})
                self.assertAlmostEqual(f.heading % 360, 80)
                break
        else:
            self.fail("no change of viewpoint")

    def test_timeout_interrupts_active_movement(self):
        from bot.game import Hands
        from bot.route import RECOVERY_LIMIT
        from tests.test_game import Fake
        f = self.scene()
        hands = Hands(Fake(), lambda: True, 1.)
        f.recovery.move_until = READY + RECOVERY_LIMIT + 1
        hands.apply(f.step(GRAY, READY + RECOVERY_LIMIT - .1))
        self.assertTrue(hands.down)
        hands.apply(f.step(GRAY, READY + RECOVERY_LIMIT))
        self.assertTrue(f.lost)
        self.assertFalse(hands.down)
