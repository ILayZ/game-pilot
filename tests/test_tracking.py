import unittest
from dataclasses import replace
from unittest.mock import patch

import play
from bot.tracking import Tracker
from tests.encounters import Frame, enemy, replay


def target(h, angle=0, score=.9):
    return replace(enemy(angle=angle, height=h)[0], sure=score)


class TrackingTest(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker({"chica"}, timeout=.35)

    def see(self, t, e, **kw):
        return self.tracker.update(t, [e], **kw)[0]

    def test_strict_until_established_and_after_expiry(self):
        for e in [target(.3, score=.6), target(.3, 40), target(.8)]:
            tr = Tracker({"chica"}, timeout=.35)
            self.assertFalse(tr.update(0, [e])[0].accepted)
            for t, h in zip([1, 1.09, 1.21], [.15, .20, .25]):
                tr.update(t, [target(h, min(e.angle, 32))])
            self.assertFalse(tr.update(1.6, [e])[0].accepted)

    def test_approach_occlusion_dip_and_closeup(self):
        a = self.see(0, target(.32))
        self.see(.09, target(.43))
        b = self.see(.21, target(.56, score=.6))
        self.assertTrue(b.accepted)
        self.assertGreater(b.ttc, 0)
        self.assertLess(b.ttc, 1)
        self.assertEqual(self.tracker.update(.25, []), [])
        c = self.see(.34, target(.8))
        self.assertEqual(a.id, c.id)
        self.assertTrue(c.accepted)
        self.assertIsNone(c.ttc)

    def test_far_enemy_is_ignored_until_it_comes_close(self):
        tr = Tracker({"chica"}, far=.35)
        rows = [tr.update(t, [target(h)])[0] for t, h in ((0, .2), (.2, .3), (.4, .34), (.6, .4))]
        self.assertEqual([r.accepted for r in rows], [False, False, False, True])
        self.assertEqual(rows[0].reason, "height")
        self.assertTrue(Tracker({"chica"}).update(0, [target(.2)])[0].accepted)      # по умолчанию как раньше

    def test_turn_duplicate_and_clip(self):
        self.see(0, target(.20))
        self.see(.1, target(.25))
        self.assertEqual(self.tracker.update(.1, [target(.6)]), [])
        self.assertIsNone(self.see(.21, target(.4), turning=True).ttc)
        self.assertIsNone(self.see(.3, target(.45)).ttc)
        self.assertIsNone(self.see(.4, replace(target(.5), box=(.46, 0, .54, .5))).ttc)

    def test_steering_does_not_reset_the_track(self):
        """Бот подруливает почти каждый такт: враг съезжает в кадре, но это тот же враг и он приближается."""
        yaw, rows = 0, []
        for i, h in enumerate([.17, .24, .33, .45]):
            rows.append(self.see(i * .25, target(h, 30 - yaw), yaw=yaw))
            yaw += 14
        self.assertEqual({r.id for r in rows}, {1})
        self.assertGreater(rows[-1].ttc, 0)

    def test_camera_rotation_is_not_a_moving_enemy(self):
        self.see(0, target(.2, 0))
        self.assertNotEqual(self.see(.2, target(.25, 0), yaw=40).id, 1)     # там же в кадре, но в другой стороне

    def test_session_keeps_the_track_while_steering(self):
        frames = [Frame(0, (target(.08),)), Frame(200, (target(.11),)), Frame(400, (target(.17, score=.6),))]
        real = play.Follower.step
        def steer(follower, gray, now, delay=.12):
            command = real(follower, gray, now)
            return command if follower.fleeing else play.Command(command.hold, None, 1.0)
        with patch.object(play.Follower, "step", steer):
            self.assertEqual(replay(frames)[-1].mode, "escape")

    def test_stationary_and_receding(self):
        for i, h in enumerate([.4, .4, .4, .39, .33, .29]):
            self.assertIsNone(self.see(i * .15, target(h)).ttc)

    def test_crossing_with_reordered_input(self):
        for t, a in [(0, -12), (.10, -5), (.22, 3), (.30, 9)]:
            observations = sorted([target(.3, a), target(.3, -a)], key=lambda e: e.angle)
            rows = self.tracker.update(t, observations)
            self.assertEqual(next(r.id for r in rows if r.enemy.angle == a), 1)
            self.assertEqual(len({r.id for r in rows}), 2)

    def test_approaching_edge_only_with_history(self):
        for i, h in enumerate([.17, .24, .33]):
            row = self.see(i * .13, target(h, 40))
        self.assertTrue(row.accepted)
        self.assertIsNone(self.see(.4, target(.33, 40)).ttc)

    def test_fastest_closing_threat_first(self):
        for i in range(3):
            rows = self.tracker.update(i * .13, [target(.55, -12), target(.14 + i*.09, 12)])
        self.assertEqual(self.tracker.pick(rows).enemy.angle, 12)

    def test_immediate_escape_on_dip(self):
        frames = [Frame(0, (target(.08),)), Frame(100, (target(.11),)),
                  Frame(220, (target(.17, score=.6),))]
        self.assertEqual(replay(frames)[-1].keys, "s")

    def test_comparison(self):
        from tests.tracking_replay import compare_filters
        results = compare_filters()
        old, new = results["single"], results["tracking"]
        self.assertEqual((old["missed"], new["missed"]), (1, 0))
        self.assertEqual(new["false_per_minute"], old["false_per_minute"])
        self.assertGreater(new["lead_ms"]["dip"], old["lead_ms"]["dip"])
