import unittest
from dataclasses import replace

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

    def test_turn_duplicate_and_clip(self):
        self.see(0, target(.20))
        self.see(.1, target(.25))
        self.assertEqual(self.tracker.update(.1, [target(.6)]), [])
        self.assertIsNone(self.see(.21, target(.4), turning=True).ttc)
        self.assertIsNone(self.see(.3, target(.45)).ttc)
        self.assertIsNone(self.see(.4, replace(target(.5), box=(.46, 0, .54, .5))).ttc)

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
