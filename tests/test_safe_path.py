"""GP-38 shadow policy regressions -- invented graph, clocks and forecast only."""
from dataclasses import replace
import io
import json
import math
import unittest
from contextlib import redirect_stdout, redirect_stderr

from bot.graph_playback import plan, GraphRun, MAX_REPLANS, WAIT_LIMIT
from bot.route_graph import Anchor, Confirmation, Edge, RouteGraph


def graph():
    ids = ("start", "risky", "safe", "junction", "gate", "exit", "near", "far")
    anchors = {a: Anchor(a, a in ("near", "far")) for a in ids}

    def edge(id, source, target, seconds, *, mode="travel", requires=(), goal=None):
        return Edge(id, source, target, id, seconds, 0., 1., requires, mode,
                    Confirmation(goal, 2) if goal else None, 12)

    edges = [edge("a-main", "start", "risky", 5),
             edge("b-detour", "start", "safe", 5),
             edge("risky-next", "risky", "junction", 5),
             edge("safe-next", "safe", "junction", 8),
             edge("goal", "junction", "gate", 1, goal="b1"),
             edge("skip", "junction", "exit", .1),
             edge("finish", "gate", "exit", 2, requires=("b1",)),
             edge("near-escape", "start", "near", 1, mode="escape"),
             edge("far-escape", "start", "far", 3, mode="escape"),
             edge("near-return", "near", "start", 1),
             edge("far-return", "far", "start", 1)]
    return RouteGraph(None, "start", "exit", ("b1",), anchors,
                      {e.id: e for e in edges})


SECTIONS = {a: i for i, a in enumerate(graph().anchors)}


def table():
    # Deliberately differing invented risks, not model estimates of this graph.
    return {h: {"groups": [
        {"version": "fixture-v1", "section": section, "manual": False,
         "mode": mode, "window": window, "status": "ok",
         "probability": .9 if section == SECTIONS["risky"] else .1,
         "baseline": .2, "train_attempts": 15, "train_censored": 0}
        for section in SECTIONS.values()
        for mode in ("normal", "escape")
        for window in ("0-20", "20-35", "background")
    ]} for h in (5, 10, 20)}


class ShadowTests(unittest.TestCase):
    def setUp(self):
        from bot import safe_path
        self.sp = safe_path
        self.graph = graph()
        self.events = []
        self.table = table()
        self.snap = safe_path.Snapshot(
            attempt="new-attempt", opportunity="junction-1",
            now=100., position_at=99.9, anchor="start",
            observed_section=SECTIONS["start"], version="fixture-v1",
            manual=False, mode="normal", last_alarm_at=90., position_confirmed=True,
            confirmed_shelters=frozenset({"near", "far"}))

    def observer(self, evaluation=None, **metadata):
        metadata = {"frozen_at": 80., "source_attempts": ("train", "calibration"),
                    **metadata}
        return self.sp.ShadowObserver(self.graph, SECTIONS,
            self.sp.FrozenForecast(self.table if evaluation is None else evaluation, **metadata),
            log=lambda k, **d: self.events.append((k, d)))

    def test_two_paths_and_required_press_baseline_exact(self):
        observer = self.observer()
        d = observer.observe(self.snap)
        expected = [e.id for e in plan(self.graph, "start", (), {}, 100., {})]
        self.assertEqual(d["baseline_path"], expected)
        self.assertEqual(expected, ["a-main", "risky-next", "goal", "finish"])
        self.assertEqual(d["shadow_path"], ["b-detour", "safe-next", "goal", "finish"])
        self.assertEqual(d["status"], "scored")
        self.assertEqual(d["reason"], "lower_hazard")
        self.assertEqual(d["alternatives"][0]["planned_goals"], ["b1"])
        self.assertTrue(all("skip" not in p["path"] for p in d["alternatives"]))
        self.assertEqual(self.events[-1], ("graph_shadow", d))
        summary = observer.report()
        self.assertEqual(summary["opportunities"], 1)
        self.assertEqual(summary["scored"], 1)
        self.assertEqual(summary["paired"], 1)
        # Independent product expression on the same invented fixture.
        direct = 1 - .9 * .1 * .9**(.2+.4)
        detour = 1 - .9**(1+.8+.2+.4)
        self.assertAlmostEqual(summary["mean_hazard_delta"], detour-direct)
        self.assertEqual(summary["mean_seconds_delta"], 3.)
        self.assertEqual(summary["proposed_deviations"], 1)

    def test_uniform_rate_longer_path_not_preferred(self):
        # Same rate everywhere. One six-second edge versus six five-second
        # edges -- the old maximum of rounded horizon estimates preferred 30s.
        names = ("start", "a", "b", "c", "d", "e", "exit")
        anchors = {name: Anchor(name, False) for name in names}
        def edge(id, src, dst, seconds):
            return Edge(id, src, dst, id, seconds, 0., 1., (), "travel", None, 12)
        edges = [edge("direct", "start", "exit", 6.)]
        edges += [edge(f"long-{i}", src, dst, 5.)
                  for i, (src, dst) in enumerate(zip(names, names[1:]))]
        g = RouteGraph(None, "start", "exit", (), anchors, {e.id: e for e in edges})
        sections = {name: i for i, name in enumerate(names)}
        data = {h: {"groups": [dict(version="fixture-v1", section=section,
                manual=False, mode="normal", window=window, status="ok",
                probability=-math.expm1(-h/120.), baseline=.2)
                for section in sections.values()
                for window in ("0-20", "20-35", "background")]}
                for h in (5, 10, 20)}
        observer = self.sp.ShadowObserver(g, sections, self.sp.FrozenForecast(
                data, frozen_at=80., source_attempts=("train",)))
        result = observer.observe(self.snap)
        self.assertEqual(result["baseline_path"], ["direct"])
        self.assertEqual(result["shadow_path"], ["direct"])
        self.assertEqual(result["reason"], "baseline_preferred")
        paths = {p["path"][0]: p for p in result["alternatives"]}
        self.assertAlmostEqual(paths["direct"]["hazard"], -math.expm1(-6/120.))
        self.assertAlmostEqual(paths["long-0"]["hazard"], -math.expm1(-30/120.))

    def test_equal_duration_uniform_rate_ignores_roundoff(self):
        # One 10s edge vs two 5s edges. Same true risk; binary64 roundoff
        # makes the split path's exposure about 2.8e-17 lower at this rate.
        names = ("start", "middle", "exit")
        anchors = {name: Anchor(name, False) for name in names}
        sections = {name: i for i, name in enumerate(names)}
        for confidence in (1., .9):
            def edge(id, src, dst, seconds, conf):
                return Edge(id, src, dst, id, seconds, 0., conf, (), "travel", None, 12)
            edges = [edge("a-direct", "start", "exit", 10., 1.),
                     edge("b-split", "start", "middle", 5., confidence),
                     edge("c-split", "middle", "exit", 5., confidence)]
            g = RouteGraph(None, "start", "exit", (), anchors, {e.id: e for e in edges})
            data = {h: {"groups": [dict(version="fixture-v1", section=section,
                    manual=False, mode="normal", window=window, status="ok",
                    probability=-math.expm1(-h*.022), baseline=.2)
                    for section in sections.values()
                    for window in ("0-20", "20-35", "background")]}
                    for h in (5, 10, 20)}
            observer = self.sp.ShadowObserver(g, sections, self.sp.FrozenForecast(
                    data, frozen_at=80., source_attempts=("train",)))
            with self.subTest(confidence=confidence):
                result = observer.observe(self.snap)
                self.assertEqual(result["baseline_path"], ["a-direct"])
                self.assertEqual(result["shadow_path"], ["a-direct"])
                self.assertEqual(result["reason"], "baseline_preferred")
                self.assertFalse(result["proposed_deviation"])
                self.assertEqual(observer.report()["proposed_deviations"], 0)
                self.assertEqual(result["hazard_delta"], 0.)

    def test_cumulative_hazard_numerical_endpoints(self):
        for probability in (0., 1., 1e-20, math.nextafter(1., 0.)):
            with self.subTest(probability=probability):
                data = table()
                for rows in data.values():
                    for row in rows["groups"]:
                        row["probability"] = probability
                result = self.observer(data).observe(self.snap)
                self.assertEqual(result["status"], "scored")
                if probability in (0., 1.):
                    self.assertEqual(result["shadow_path"], result["baseline_path"])
                else:
                    # Equal probability at different horizons is NOT equal
                    # rate. The detour has lower cumulative exposure here.
                    self.assertEqual(result["shadow_path"][0], "b-detour")
                for p in result["alternatives"]:
                    self.assertTrue(0. <= p["hazard"] <= 1.)
                    if probability == 0.:
                        self.assertEqual(p["hazard"], 0.)
                    elif probability == 1.:
                        self.assertEqual(p["hazard"], 1.)
                    elif probability == 1e-20:
                        # Nonzero despite 1-p rounding to 1 in binary64.
                        exposure = math.fsum(e["seconds"]/e["horizon"]
                                             for e in p["estimate_inputs"])
                        self.assertGreater(p["hazard"], 0.)
                        self.assertAlmostEqual(p["hazard"]/probability, exposure)
                json.dumps(result, allow_nan=False)

    def test_incomplete_support_never_treated_as_low_risk(self):
        for kind in ("missing", "insufficient_data", "nan", "bool", "duplicate"):
            with self.subTest(kind=kind):
                data = table()
                groups = data[5]["groups"]
                entry = next(g for g in groups if g["section"] == SECTIONS["risky"]
                             and g["mode"] == "normal" and g["window"] == "0-20")
                if kind == "missing":
                    groups.remove(entry)
                elif kind == "insufficient_data":
                    entry.update(status=kind, probability=None, baseline=None)
                elif kind == "nan":
                    entry["probability"] = float("nan")
                elif kind == "bool":
                    entry["probability"] = True
                else:
                    groups.append(dict(entry))
                d = self.observer(data).observe(self.snap)
                self.assertEqual(d["status"], "fallback")
                self.assertEqual(d["shadow_path"], d["baseline_path"])
                self.assertTrue(d["reason"].startswith("forecast_"))
                self.assertIsNone(d["hazard_delta"])

    def test_mismatched_metadata_and_future_evidence(self):
        for s in (replace(self.snap, version="other"),
                  replace(self.snap, manual=True),
                  replace(self.snap, last_alarm_at=101.),
                  replace(self.snap, alarm_known=False)):
            with self.subTest(s=s):
                d = self.observer().observe(s)
                self.assertEqual(d["status"], "fallback")
        for metadata in ({"frozen_at": 101.}, {"source_attempts": ("new-attempt",)}):
            d = self.observer(**metadata).observe(self.snap)
            self.assertEqual(d["status"], "fallback")
            self.assertEqual(d["reason"], "forecast_not_historical")

    def test_unknown_stale_mismatched_position(self):
        for s in (replace(self.snap, position_confirmed=False),
                  replace(self.snap, position_at=None),
                  replace(self.snap, position_at=98.),
                  replace(self.snap, position_at=101.),
                  replace(self.snap, observed_section=None),
                  replace(self.snap, observed_section=SECTIONS["safe"])):
            with self.subTest(s=s):
                d = self.observer().observe(s)
                self.assertEqual(d["status"], "fallback")
                self.assertIsNone(d["shadow_path"])
                self.assertEqual(d["reason"], "unknown_or_stale_position")

    def test_unavailable_shelter_and_exhausted_return_are_excluded(self):
        s = replace(self.snap, escape=True, mode="escape",
                    visits={"near-return": 2})
        d = self.observer().observe(s)
        self.assertEqual(d["baseline_path"], ["near-escape"])
        self.assertEqual(d["shadow_path"], ["far-escape"])
        self.assertEqual(d["reason"], "baseline_shelter_rejected")
        self.assertIsNone(d["hazard_delta"])  # no comparable safe baseline
        self.assertTrue(any(a["reason"] == "shelter_no_exit"
                            for a in d["alternatives"]))
        s = replace(s, visits={}, confirmed_shelters=frozenset({"far"}))
        d = self.observer().observe(s)
        self.assertEqual(d["shadow_path"], ["far-escape"])
        self.assertTrue(any(a["reason"] == "shelter_unconfirmed"
                            for a in d["alternatives"]))
        s = replace(s, confirmed_shelters=frozenset())
        d = self.observer().observe(s)
        self.assertEqual(d["status"], "fallback")
        self.assertEqual(d["reason"], "no_eligible_alternative")

    def test_chase_active_interaction_wait_and_replan_guards(self):
        for s, reason in [
            (replace(self.snap, chase=True), "chase_active"),
            (replace(self.snap, interaction_pending=True), "interaction_pending"),
            (replace(self.snap, in_transition=True), "in_transition"),
            (replace(self.snap, wait_since=100.-WAIT_LIMIT), "wait_limit"),
            (replace(self.snap, replans=MAX_REPLANS), "switch_limit")]:
            with self.subTest(reason=reason):
                d = self.observer().observe(s)
                self.assertEqual(d["status"], "fallback")
                self.assertEqual(d["reason"], reason)
                self.assertIsNone(d["shadow_path"])  # no new action

    def test_no_alternative_and_switch_budget_per_attempt(self):
        observer = self.observer()
        for i in range(MAX_REPLANS):
            d = observer.observe(replace(self.snap, opportunity=str(i)))
            self.assertEqual(d["status"], "scored")
        d = observer.observe(replace(self.snap, opportunity="next"))
        self.assertEqual(d["status"], "fallback")
        self.assertEqual(d["reason"], "switch_limit")
        self.assertEqual(d["shadow_path"], d["baseline_path"])
        # New attempt has a separate proposed-deviation budget.
        d = observer.observe(replace(self.snap, attempt="newer", opportunity="0"))
        self.assertEqual(d["status"], "scored")
        blocked = replace(self.snap, blocked={"a-main": 101., "b-detour": 101.})
        d = self.observer().observe(blocked)
        self.assertEqual(d["reason"], "no_baseline_path")
        self.assertIsNone(d["shadow_path"])
        only = replace(self.snap, blocked={"b-detour": 101.})
        d = self.observer().observe(only)
        self.assertEqual(d["reason"], "no_alternative")
        self.assertEqual(d["shadow_path"], d["baseline_path"])

    def test_duplicate_opportunity_counts_once(self):
        observer = self.observer()
        a = observer.observe(self.snap)
        b = observer.observe(self.snap)
        self.assertEqual(a, b)
        self.assertEqual(observer.report()["opportunities"], 1)
        self.assertEqual(len(self.events), 1)

    def test_duplicate_changed_snapshot_is_rejected(self):
        observer = self.observer()
        blocked = {}
        original = replace(self.snap, blocked=blocked)
        first = observer.observe(original)
        self.assertEqual(observer.observe(replace(original, blocked={})), first)
        blocked["a-main"] = 101.
        with self.assertRaisesRegex(ValueError, "snapshot"):
            observer.observe(original)
        with self.assertRaisesRegex(ValueError, "snapshot"):
            observer.observe(replace(self.snap, now=101.))
        self.assertEqual(observer.report()["opportunities"], 1)
        self.assertEqual(len(self.events), 1)

    def test_coverage_denominator_and_no_heldout_data_reads(self):
        data = table()
        for rows in data.values():
            for g in rows["groups"]:
                g["observed"] = 1.0  # must never be used for path scoring
                g["test_attempts"] = 0
        observer = self.observer(data)
        a = observer.observe(self.snap)
        self.assertEqual(a["shadow_path"], ["b-detour", "safe-next", "goal", "finish"])
        observer.observe(replace(self.snap, opportunity="unknown", position_at=None))
        observer.observe(replace(self.snap, opportunity="support", version="other"))
        observer.observe(replace(self.snap, opportunity="chase", chase=True))
        report = observer.report()
        self.assertEqual(report["opportunities"], 4)
        self.assertEqual(report["scored"], 1)
        self.assertEqual(report["fallbacks"], 3)
        self.assertEqual(report["paired"], 1)
        self.assertEqual(report["coverage"], .25)
        self.assertEqual(report["fallback_reasons"]["unknown_or_stale_position"], 1)
        self.assertEqual(report["fallback_reasons"]["forecast_missing_group"], 1)
        self.assertEqual(report["fallback_reasons"]["chase_active"], 1)

    def test_unsupported_long_edge_and_boundary_windows(self):
        edge = self.graph.edges["risky-next"]
        edges = dict(self.graph.edges)
        edges[edge.id] = replace(edge, seconds=21.)
        self.graph = RouteGraph(None, self.graph.start, self.graph.finish,
                                self.graph.required_goals, dict(self.graph.anchors), edges)
        d = self.observer().observe(self.snap)
        self.assertEqual(d["reason"], "forecast_horizon_unavailable")
        self.assertEqual(d["status"], "fallback")
        self.assertEqual(self.sp.alarm_window(20., 0.), "20-35")
        self.assertEqual(self.sp.alarm_window(35., 0.), "background")
        self.assertEqual(self.sp.alarm_window(19.999, 0.), "0-20")
        self.assertEqual(self.sp.alarm_window(0., 0.), "0-20")
        self.assertEqual(self.sp.alarm_window(100., None), "background")

    def test_comparison_does_not_change_controller_or_inputs(self):
        from bot.graph_playback import GraphRoutes
        from tests.test_graph_playback import FakeRoute
        routes = GraphRoutes(self.graph, {e.id: FakeRoute(e.source, e.target)
                                           for e in self.graph.edges.values()})
        before_events, after_events = [], []
        before = GraphRun(routes, lambda k, **d: before_events.append((k, d)))
        self.assertEqual(before.next_edge("start", 100.).id, "a-main")
        blocked, visits = {"b-detour": 101.}, {}
        untouched = (dict(blocked), dict(visits), dict(self.graph.edges))
        self.observer().observe(replace(self.snap, blocked=blocked, visits=visits))
        self.assertEqual((blocked, visits, dict(self.graph.edges)), untouched)
        after = GraphRun(routes, lambda k, **d: after_events.append((k, d)))
        self.assertEqual(after.next_edge("start", 100.).id, "a-main")
        self.assertEqual(before_events, after_events)

    def test_candidate_limit_fails_closed(self):
        from unittest.mock import patch
        with patch.object(self.sp, "MAX_CANDIDATES", 1):
            d = self.observer().observe(self.snap)
        self.assertEqual(d["reason"], "search_limit")
        self.assertEqual(d["shadow_path"], d["baseline_path"])
        self.assertEqual(d["status"], "fallback")

    def test_frozen_table_and_observed_report_are_immutable(self):
        observer = self.observer()
        for h in self.table:
            for g in self.table[h]["groups"]:
                g["status"] = "insufficient_data"
        d = observer.observe(self.snap)
        self.assertEqual(d["reason"], "lower_hazard")
        d["shadow_path"].clear()
        self.assertEqual(observer.observe(self.snap)["shadow_path"][0], "b-detour")

    def test_exact_frozen_contract_json_horizons_and_windows(self):
        data = {str(h): rows for h, rows in table().items()}
        observer = self.observer(data)
        d = observer.observe(self.snap)
        safe = next(a for a in d["alternatives"] if a["path"] == d["shadow_path"])
        self.assertEqual([(i["horizon"], i["window"], i["hypothetical"])
                          for i in safe["estimate_inputs"]],
                         [(5, "0-20", False), (10, "0-20", True),
                          (5, "20-35", True), (5, "20-35", True)])
        self.assertEqual(safe["estimate_inputs"][1]["baseline"], .2)
        self.assertEqual(safe["estimate_inputs"][1]["train_attempts"], 15)
        self.assertEqual(safe["estimate_inputs"][1]["train_censored"], 0)

    def test_demo_entrypoint_runs_no_game_and_json(self):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.sp.main(["--demo"])
        doc = json.loads(out.getvalue())
        self.assertEqual(doc["kind"], "synthetic_shadow_demo")
        self.assertEqual(len(doc["decisions"]), doc["summary"]["opportunities"])
        self.assertGreaterEqual(doc["summary"]["opportunities"], 6)
        self.assertGreater(doc["summary"]["fallbacks"], 0)


if __name__ == "__main__":
    unittest.main()
