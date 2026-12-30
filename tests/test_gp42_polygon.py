"""Synthetic GP-42B regression witnesses. No game, images, input APIs."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gp42_polygon as g


class PolygonTests(unittest.TestCase):
    def test_graph_is_unit_elbow_and_labels(self):
        self.assertEqual(g.xy(100),(0,0))
        self.assertEqual(g.xy(161),(61,0))
        self.assertEqual(g.xy(176),(61,15))
        self.assertEqual(g.xy(207),(92,15))
        self.assertEqual((g.heading_for(160),g.heading_for(161),g.heading_for(176)),("E","N","E"))
        points=[g.xy(n) for n in range(100,208)]
        self.assertEqual(len(set(points)),108)
        self.assertTrue(all(abs(a[0]-b[0])+abs(a[1]-b[1])==1 for a,b in zip(points,points[1:])))

    def test_reset_delay_truth_distinct(self):
        s=g.Scenario(1,delay=2,weak_node=None)
        env=g.Polygon(s)
        o=env.reset()
        step=env.step(g.Command("advance",101))
        self.assertEqual(step.truth.node,101)
        self.assertEqual(step.observation.node,100)
        self.assertEqual(step.observation.source_tick,0)
        self.assertEqual(step.truth.tick,1)
        self.assertEqual(env.reset(),o)
        self.assertEqual(env.truth().node,100)

    def test_baseline_candidate_turn_wrong_view(self):
        s=g.targeted()[0]
        b,c=g.episode(s,False,trace=True),g.episode(s,True,trace=True)
        self.assertEqual((b["terminal"],b["loss_node"]),("route_loss",161))
        self.assertEqual((c["terminal"],c["max_node"]),("confirmed",176))
        self.assertEqual(c["look_count"],1)
        self.assertEqual(c["recovery_count"],1)
        self.assertFalse(c["reached_207"])
        # Policy receives only a possibly wrong observed node; look/recover
        # consumes ticks but doesn't teleport.
        self.assertEqual(c["trace"][0]["observation"]["node"],164)
        self.assertEqual(c["trace"][0]["truth_after"]["node"],161)
        self.assertTrue(all(t["truth_after"]["node"]==161 for t in c["trace"][:2]))

    def test_correct_repeat_missing_second_view(self):
        correct,repeat,missing=g.targeted()[1:4]
        self.assertEqual(g.episode(correct,False)["terminal"],"confirmed")
        self.assertEqual(g.episode(correct,True)["terminal"],"confirmed")
        self.assertEqual(g.episode(repeat,True)["terminal"],"route_loss")
        m=g.episode(missing,True)
        self.assertEqual(m["terminal"],"confirmed")
        self.assertEqual(m["recovery_count"],1)

    def test_false_goal_never_ground_truth(self):
        s=g.targeted()[-1]
        b,c=g.episode(s,False),g.episode(s,True)
        self.assertTrue(b["false_success"])
        self.assertFalse(b["reached_207"])
        self.assertFalse(b["synthetic_objective_confirmed"])
        self.assertEqual(b["max_node"],203)
        self.assertTrue(c["synthetic_objective_confirmed"])
        self.assertTrue(c["reached_207"])

    def test_obstacle_stays_in_place(self):
        s=g.Scenario(12,weak_node=None,obstacle_node=100,blocked_ticks=2)
        env=g.Polygon(s)
        x=env.step(g.Command("advance",101))
        self.assertEqual(x.truth.node,100)
        self.assertIn("blocked",x.events)
        self.assertEqual(env.blocked_attempts,1)
        env.step(g.Command("wait"))
        x=env.step(g.Command("advance",101))
        self.assertEqual(x.truth.node,101)

    def test_shelter_and_capture_separate(self):
        shelter,open_space=g.targeted()[5:7]
        hidden=g.episode(shelter,False)
        caught=g.episode(open_space,False)
        self.assertGreater(hidden["hide_count"],0)
        self.assertFalse(hidden["capture"])
        self.assertTrue(caught["capture"])
        self.assertFalse(caught["route_loss_161_176"])
        self.assertFalse(caught["reached_161"])

    def test_action_and_terminal_guards(self):
        env=g.Polygon(g.Scenario(1,weak_node=None,max_ticks=1))
        with self.assertRaises(ValueError):env.step(g.Command("press_key"))
        with self.assertRaises(ValueError):env.step(g.Command("look",observed_tick=0))
        with self.assertRaises(ValueError):env.step(g.Command("advance"))
        self.assertTrue(env.step(g.Command("wait")).done)
        with self.assertRaises(RuntimeError):env.step(g.Command("wait"))

    def test_candidate_only_changes_weak_rule(self):
        s=g.Scenario(17,weak_node=None,delay=2,obstacle_node=130,blocked_ticks=2,
                     encounter_node=145,encounter_ticks=4,shelter=True)
        self.assertEqual(g.episode(s,False,trace=True),g.episode(s,True,trace=True))

    def test_seed_determinism_and_paired_metrics(self):
        scenarios=tuple(g.development(s) for s in g.DEV_SEEDS[:20])
        a,b=g.compare(scenarios),g.compare(scenarios)
        for k in ("pairs","baseline","candidate","paired_terminal_transitions"):
            self.assertEqual(a[k],b[k])
        self.assertEqual(a["throughput"]["episodes"],40)
        self.assertGreater(a["throughput"]["episodes_per_minute"],0)
        self.assertEqual(sum(a["paired_terminal_transitions"].values()),20)
        with self.assertRaises(ValueError):g.compare((scenarios[0],scenarios[0]))

    def test_cli_writes_receipt_and_never_promotes(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/"report.json"
            with patch("sys.argv",["gp42_polygon","--output",str(output)]):
                g.main()
            r=json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(r["scope"],"synthetic-development-only")
            self.assertEqual(len(r["development"]["pairs"]),200)
            self.assertEqual(len(r["targeted"]["pairs"]),8)
            self.assertEqual(r["gate"]["held_out_status"],"not_received_or_evaluated")
            self.assertFalse(r["gate"]["live_eligible"])
            self.assertFalse(r["gate"]["development_threshold_met"])
            self.assertEqual(len(r["code_sha256"]),64)


if __name__=="__main__":
    unittest.main()
