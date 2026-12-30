"""GP-38: observational comparison of GP-11 paths (no input side effects).

Consume the frozen GP-37 group-table contract, never fit a model or read a
current attempt's future. Risk here is a duration-adjusted cumulative
heuristic over historical horizon estimates, NOT a calibrated probability
of being caught on that path. The default GP-11 controller is intentionally untouched.
"""
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
import json
import math
import re
from types import MappingProxyType

from .graph_playback import (FRESH_THREAT, MAX_EDGE_ATTEMPTS, MAX_REPLANS,
                             WAIT_LIMIT, costs, plan)

HORIZONS = (5, 10, 20)
MAX_CANDIDATES = 128
MAX_EXPANSIONS = 4096
MAX_REJECTIONS = 128
RISK_REL_TOL = 1e-9
MODES = ("normal", "escape", "hide")
WINDOWS = ("0-20", "20-35", "background")
KEY = ("version", "section", "manual", "mode", "window")


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _probability(x):
    return _number(x) and 0 <= x <= 1


def alarm_window(now, alarm_at):
    """Same half-open windows as GP-37; use only the last delivered alarm."""
    if alarm_at is None or now - alarm_at >= 35:
        return "background"
    return "0-20" if now - alarm_at < 20 else "20-35"


@dataclass(frozen=True)
class Snapshot:
    """One explicit, unique hypothetical GP-11 decision opportunity.

    Times share one clock with the historical receipt; prior observation
    timestamps must precede now. A last-known anchor is not confirmation.
    """
    attempt: str
    opportunity: str
    now: float
    position_at: float | None
    anchor: str
    observed_section: int | None
    version: str
    manual: bool
    mode: str
    last_alarm_at: float | None
    position_confirmed: bool = False
    alarm_known: bool = True
    confirmed: tuple[str, ...] = ()
    blocked: Mapping = field(default_factory=dict)
    visits: Mapping = field(default_factory=dict)
    confirmed_shelters: frozenset[str] = frozenset()
    escape: bool = False
    chase: bool = False
    interaction_pending: bool = False
    in_transition: bool = False
    wait_since: float | None = None
    replans: int = 0


class FrozenForecast:
    """Copy the group rows at entry; do not use observed/Brier/test labels.

    The caller must attest that all source attempts (both fit and evaluation
    splits) ended before frozen_at and that the evaluated attempt is new.
    The GP-37 result does not itself contain that provenance. We fail closed
    when receipt information is absent or contradicts the snapshot.
    """
    def __init__(self, evaluation, *, frozen_at, source_attempts):
        self.frozen_at = frozen_at
        self.source_attempts = frozenset(source_attempts) if isinstance(
            source_attempts, (list, tuple, set, frozenset)) and all(
                isinstance(x, str) and x for x in source_attempts) else frozenset()
        self._rows, self._invalid, self._duplicates = {}, set(), set()
        for h in HORIZONS:
            groups = evaluation.get(h) if isinstance(evaluation, Mapping) else None
            # JSON object keys are strings; support exactly one representation.
            if isinstance(evaluation, Mapping) and str(h) in evaluation:
                if h in evaluation:
                    self._invalid.add(h)
                    continue
                groups = evaluation[str(h)]
            rows = groups.get("groups") if isinstance(groups, Mapping) else None
            if not isinstance(rows, (list, tuple)):
                self._invalid.add(h)
                continue
            for row in rows:
                if not isinstance(row, Mapping) or any(k not in row for k in KEY):
                    self._invalid.add(h)
                    continue
                version, section, manual, mode, window = (row[k] for k in KEY)
                if (not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", version)
                        or type(section) is not int or section < 0
                        or type(manual) is not bool or mode not in MODES
                        or window not in WINDOWS):
                    self._invalid.add(h)
                    continue
                key = (h, version, section, manual, mode, window)
                if key in self._rows:
                    self._duplicates.add(key)
                    continue
                # Deliberately exclude all evaluation labels/observed seconds.
                self._rows[key] = {k: row.get(k) for k in
                    ("status", "probability", "baseline", "train_attempts", "train_censored")}

    def historical(self, snapshot):
        return (_number(self.frozen_at) and self.frozen_at < snapshot.now
                and bool(self.source_attempts) and snapshot.attempt not in self.source_attempts)

    def estimate(self, h, version, section, manual, mode, window):
        key = (h, version, section, manual, mode, window)
        out = dict(horizon=h, version=version, section=section, manual=manual,
                   mode=mode, window=window, probability=None, baseline=None)
        reason = "invalid_table" if h in self._invalid else "duplicate_group" if key in self._duplicates else None
        row = self._rows.get(key)
        if row is not None:
            for k in ("train_attempts", "train_censored"):
                x = row[k]
                out[k] = x if type(x) is int and x >= 0 else None
        if reason is None:
            if row is None:
                reason = "missing_group"
            elif row["status"] != "ok":
                reason = "insufficient_data"
            elif not all(_probability(row[k]) for k in ("probability", "baseline")):
                reason = "invalid_estimate"
            else:
                for k in ("probability", "baseline"):
                    out[k] = row[k]
        out.update(status="ok" if reason is None else "unavailable", reason=reason)
        return out


def _ids(path):
    return [edge.id for edge in path] if path is not None else None


def _path_info(path, shelter=None, return_path=None):
    """Do not count a planned confirmation as executed."""
    return dict(path=_ids(path), seconds=sum(e.seconds for e in path),
                legacy_cost=sum(sum(costs(e).values()) for e in path),
                time_confidence_cost=sum(e.seconds * (2 - e.confidence) for e in path),
                planned_goals=[e.confirmation.goal for e in path if e.confirmation],
                shelter=shelter, return_path=_ids(return_path), hazard=None,
                risk_exposure=None, estimate_inputs=[], status="candidate", reason=None)


def _candidates(graph, s):
    """Enumerate simple (anchor, ordered goal prefix) paths, with hard caps.

    No graph state is changed. The same edge availability and goals as GP-11
    apply. Escape ends at the *first* taught safe_wait anchor; availability
    and a remaining GP-11 travel exit are verified before it is usable.
    """
    prefix = graph.required_goals
    outgoing = {}
    for edge in sorted(graph.edges.values(), key=lambda e: e.id):
        outgoing.setdefault(edge.source, []).append(edge)
    initial = (s.anchor, len(s.confirmed))
    stack = [(initial, (), frozenset({initial}))]
    paths, pruned, rejection_counts = [], [], Counter()
    expansions = 0

    def reject(path, reason):
        rejection_counts[reason] += 1
        if len(pruned) < MAX_REJECTIONS:
            pruned.append(dict(path=_ids(path), reason=reason))

    while stack:
        state, path, seen = stack.pop()
        here, n = state
        expansions += 1
        if expansions > MAX_EXPANSIONS:
            return paths, pruned, rejection_counts, "search_limit"
        if s.escape and graph.anchors[here].safe_wait:
            item = _path_info(path, shelter=here)
            if here not in s.confirmed_shelters:
                item.update(status="rejected", reason="shelter_unconfirmed")
            else:
                used = Counter(e.id for e in path)
                visits = dict(s.visits)
                for id, count in used.items():
                    visits[id] = visits.get(id, 0) + count
                exit_path = plan(graph, here, prefix[:n], s.blocked, s.now, visits)
                # GP-11's base plan does not debit repeated edge IDs along
                # its proposed future path. Refuse an exit that would violate
                # the attempt cap even if the static search returns it.
                if exit_path is None or any(visits.get(id, 0) + count > MAX_EDGE_ATTEMPTS
                        for id, count in Counter(e.id for e in exit_path).items()):
                    item.update(status="rejected", reason="shelter_no_exit")
                else:
                    item["return_path"] = _ids(exit_path)
            paths.append((path, item))
        elif not s.escape and here == graph.finish:
            if n == len(prefix):
                paths.append((path, _path_info(path)))
            else:
                reject(path, "finish_before_goals")
        else:
            for edge in reversed(outgoing.get(here, ())):
                if edge.mode != ("escape" if s.escape else "travel"):
                    continue
                next_path = path + (edge,)
                if s.blocked.get(edge.id, float("-inf")) > s.now:
                    reject(next_path, "blocked")
                    continue
                used = sum(e.id == edge.id for e in path)
                if s.visits.get(edge.id, 0) + used >= MAX_EDGE_ATTEMPTS:
                    reject(next_path, "edge_attempt_limit")
                    continue
                if not set(edge.requires) <= set(prefix[:n]):
                    reject(next_path, "requires_unconfirmed_goal")
                    continue
                m = n
                if edge.confirmation:
                    if s.escape or n == len(prefix) or edge.confirmation.goal != prefix[n]:
                        reject(next_path, "goal_order_or_repeat")
                        continue
                    m += 1
                successor = edge.target, m
                if successor in seen:
                    reject(next_path, "state_cycle")
                    continue
                stack.append((successor, next_path, seen | {successor}))
                # Avoid unbounded pending states as well as visited states.
                if len(stack) + expansions > MAX_EXPANSIONS:
                    return paths, pruned, rejection_counts, "search_limit"
        if len(paths) > MAX_CANDIDATES:
            return paths[:MAX_CANDIDATES], pruned, rejection_counts, "search_limit"
    return sorted(paths, key=lambda x: _ids(x[0])), pruned, rejection_counts, None


def _score(path, info, sections, s, frozen):
    when = s.now
    for edge in path:
        h = next((h for h in HORIZONS if edge.seconds <= h), None)
        section = sections.get(edge.source)
        if h is None:
            info.update(status="unavailable", reason="forecast_horizon_unavailable")
            return
        if type(section) is not int or section < 0:
            info.update(status="unavailable", reason="forecast_section_unmapped")
            return
        # The source of a future edge is a hypothetical mapped section, not
        # a claim of confirmed position there. No future alarm or observed
        # outcome is read. Do not extrapolate a 20s probability to longer edges.
        estimate = frozen.estimate(h, s.version, section, s.manual, s.mode,
                                    alarm_window(when, s.last_alarm_at))
        estimate.update(edge=edge.id, seconds=edge.seconds, planned_at=when,
                        hypothetical=bool(info["estimate_inputs"]))
        info["estimate_inputs"].append(estimate)
        if estimate["status"] != "ok":
            info.update(status="unavailable", reason="forecast_" + estimate["reason"])
            return
        when += edge.seconds
    if not info["estimate_inputs"]:
        info.update(status="unavailable", reason="forecast_empty_path")
        return
    # Historical P_h is a horizon-specific conditional estimate. Assume
    # a constant within-edge hazard rate and independent edge survival
    # factors for this *hypothetical* route; neither is validated in play.
    # Work in negative-log-survival space for near-zero probabilities and
    # long paths, then map to [0,1] with expm1. P==1 has infinite exposure
    # even for a fractional horizon; represent that explicitly as JSON null
    # with status=scored and hazard=1. Never silently clip input estimates.
    inputs = info["estimate_inputs"]
    if any(e["probability"] == 1 for e in inputs):
        exposure, hazard = None, 1.
    else:
        exposure = math.fsum(-math.log1p(-e["probability"]) *
                             (e["seconds"] / e["horizon"]) for e in inputs)
        hazard = -math.expm1(-exposure)
    info.update(hazard=hazard, risk_exposure=exposure, status="scored")


def _risk_rank(info):
    # Finite log-survival exposure preserves ordering even if displayed
    # hazards round to 1. Exact P_h=1 in any edge is ranked as infinity.
    return float("inf") if info["risk_exposure"] is None else info["risk_exposure"]


def _snapshot_copy(s):
    # Snapshot is frozen but caller-owned mappings can still mutate.
    # Normalize MappingProxyType (and other Mapping instances) to dict.
    return deepcopy(replace(s,
        blocked=dict(s.blocked) if isinstance(s.blocked, Mapping) else s.blocked,
        visits=dict(s.visits) if isinstance(s.visits, Mapping) else s.visits))


class ShadowObserver:
    """Non-controlling, bounded comparison of identical snapshots.

    Caller invokes at decision opportunities, not every frame. Repeated
    (attempt, opportunity) with the same snapshot is idempotent and
    contributes once to coverage. A conflicting snapshot raises ValueError.
    The counter limits *proposed* deviations, not actual GP-11 switches.
    """
    def __init__(self, graph, sections, forecast, log=None):
        self.graph = graph
        self.sections = MappingProxyType(dict(sections))
        self.forecast = forecast
        self.log = log
        self._results, self._snapshots, self._deviations = {}, {}, Counter()

    def observe(self, snapshot):
        s = snapshot
        if not isinstance(s.attempt, str) or not s.attempt or not isinstance(s.opportunity, str) or not s.opportunity:
            raise ValueError("attempt and opportunity need stable, nonempty string IDs")
        key = s.attempt, s.opportunity
        frozen_snapshot = _snapshot_copy(s)
        if key in self._results:
            if frozen_snapshot != self._snapshots[key]:
                raise ValueError("conflicting snapshot for existing attempt/opportunity")
            return deepcopy(self._results[key])
        decision = self._compare(frozen_snapshot)
        # Copy for both the caller and the log; neither can rewrite receipts.
        self._snapshots[key] = frozen_snapshot
        self._results[key] = deepcopy(decision)
        if self.log is not None:
            self.log("graph_shadow", **deepcopy(decision))
        return decision

    def _compare(self, s):
        d = dict(attempt=s.attempt, opportunity=s.opportunity,
                 baseline_path=None, shadow_path=None, status="fallback",
                 reason=None, alternatives=[], rejected_transitions=[],
                 rejection_counts={}, hazard_delta=None, seconds_delta=None,
                 proposed_deviation=False)
        def fallback(reason, keep=False):
            d.update(reason=reason, shadow_path=d["baseline_path"] if keep else None)
            return d

        section = self.sections.get(s.anchor)
        if (s.position_confirmed is not True or not _number(s.now) or not _number(s.position_at)
                or not 0 <= s.now - s.position_at <= FRESH_THREAT
                or s.anchor not in self.graph.anchors
                or type(s.observed_section) is not int or s.observed_section < 0
                or type(section) is not int or section != s.observed_section):
            return fallback("unknown_or_stale_position")
        if s.chase is not False:
            return fallback("chase_active")
        if s.interaction_pending is not False:
            return fallback("interaction_pending")
        if s.in_transition is not False:
            return fallback("in_transition")
        if s.wait_since is not None and (not _number(s.wait_since)
                or s.wait_since > s.now or s.now - s.wait_since >= WAIT_LIMIT):
            return fallback("wait_limit")
        if type(s.replans) is not int or not 0 <= s.replans < MAX_REPLANS:
            return fallback("switch_limit")
        if (type(s.escape) is not bool
                or not isinstance(s.confirmed, tuple)
                or tuple(s.confirmed) != self.graph.required_goals[:len(s.confirmed)]
                or not isinstance(s.visits, Mapping) or not isinstance(s.blocked, Mapping)
                or any(type(v) is not int or v < 0 for v in s.visits.values())
                or any(not _number(v) for v in s.blocked.values())
                or not isinstance(s.confirmed_shelters, frozenset)):
            return fallback("invalid_snapshot")
        baseline = plan(self.graph, s.anchor, s.confirmed, s.blocked, s.now,
                        s.visits, escape=s.escape)
        d["baseline_path"] = _ids(baseline)
        if baseline is None:
            return fallback("no_baseline_path")
        if not baseline:
            return fallback("already_waiting_or_finished", keep=True)
        if self._deviations[s.attempt] + s.replans >= MAX_REPLANS:
            return fallback("switch_limit", keep=True)
        if (not isinstance(s.version, str) or type(s.manual) is not bool
                or s.mode != ("escape" if s.escape else "normal")):
            return fallback("forecast_context_unavailable", keep=True)
        if s.alarm_known is not True:
            return fallback("unknown_alarm_history", keep=True)
        if s.last_alarm_at is not None and (not _number(s.last_alarm_at) or s.last_alarm_at > s.now):
            return fallback("unknown_alarm_history", keep=True)
        if not self.forecast.historical(s):
            return fallback("forecast_not_historical", keep=True)
        paths, pruned, reasons, limit = _candidates(self.graph, s)
        d.update(alternatives=[info for _, info in paths],
                 rejected_transitions=pruned, rejection_counts=dict(sorted(reasons.items())))
        if limit:
            return fallback(limit, keep=True)
        # Baseline must appear in the enumerator (possibly rejected as a
        # shelter trap). Any divergence from GP-11 semantics fails closed.
        base = next((p for p in d["alternatives"] if p["path"] == d["baseline_path"]), None)
        if base is None:
            return fallback("baseline_not_enumerated", keep=True)
        for path, info in paths:
            if info["status"] != "rejected":
                _score(path, info, self.sections, s, self.forecast)
        unavailable = [p for p in d["alternatives"] if p["status"] == "unavailable"]
        usable = [p for p in d["alternatives"] if p["status"] == "scored"]
        if unavailable:
            # Missing information about *any* structurally feasible path is
            # not evidence that the supported subset is safer.
            return fallback(unavailable[0]["reason"], keep=True)
        if not usable:
            return fallback("no_eligible_alternative", keep=True)
        if len(usable) < 2 and base["status"] == "scored":
            return fallback("no_alternative", keep=True)

        # Define one equivalence band relative to the global minimum.
        # Pairwise approximate comparisons need not be transitive and
        # can make ranking traversal-order dependent. An absolute floor
        # would erase genuinely different very small positive exposures.
        min_risk = min(_risk_rank(p) for p in usable)
        def risk_tied(p):
            return math.isclose(_risk_rank(p), min_risk,
                                rel_tol=RISK_REL_TOL, abs_tol=0.)
        eligible = [p for p in usable if risk_tied(p)]

        def time_rank(p):
            return (p["time_confidence_cost"], p["seconds"], p["legacy_cost"])

        best = min(eligible, key=lambda p: (*time_rank(p), p["path"]))
        # Keep the existing route on a tied risk/time/legacy score; do
        # not oscillate for deterministic identifier tie breaking.
        base_tied = base["status"] == "scored" and risk_tied(base)
        if base_tied and time_rank(best) == time_rank(base):
            best = base
        d.update(status="scored", shadow_path=best["path"])
        if base["status"] != "scored":
            d["reason"] = "baseline_shelter_rejected"
        else:
            d["hazard_delta"] = 0. if base_tied else best["hazard"] - base["hazard"]
            d["seconds_delta"] = best["seconds"] - base["seconds"]
            d["reason"] = ("baseline_preferred" if best is base else
                           "time_tiebreak" if base_tied else
                           "lower_hazard" if best["hazard"] < base["hazard"] else
                           "lower_exposure")
        # Only a different first edge is a proposed deviation at this
        # opportunity. A later branch is reevaluated when reached.
        d["proposed_deviation"] = best["path"][0] != d["baseline_path"][0]
        if d["proposed_deviation"]:
            self._deviations[s.attempt] += 1
        for p in usable:
            p["reason"] = ("shadow_selected" if p is best else
                           ("higher_hazard" if p["hazard"] > best["hazard"]
                            else "higher_exposure") if not risk_tied(p) else
                           "higher_time_cost" if time_rank(p) > time_rank(best) else
                           "equal_rank_not_selected")
        return d

    def report(self):
        rows = list(self._results.values())
        n = len(rows)
        scored = sum(d["status"] == "scored" for d in rows)
        paired = [d for d in rows if d["hazard_delta"] is not None]
        reasons = Counter(d["reason"] for d in rows if d["status"] == "fallback")
        return dict(opportunities=n, scored=scored, fallbacks=n-scored,
                    coverage=scored/n if n else None, paired=len(paired),
                    fallback_reasons=dict(sorted(reasons.items())),
                    proposed_deviations=sum(d["proposed_deviation"] for d in rows),
                    baseline_structural_rejects=sum(d["reason"] == "baseline_shelter_rejected" for d in rows),
                    mean_hazard_delta=sum(d["hazard_delta"] for d in paired)/len(paired) if paired else None,
                    mean_seconds_delta=sum(d["seconds_delta"] for d in paired)/len(paired) if paired else None)


def demo():
    """Invented graph and frozen probabilities only; no files or detector."""
    from dataclasses import replace
    from .route_graph import Anchor, Confirmation, Edge, RouteGraph
    anchors = {a: Anchor(a, a in ("cover", "trap")) for a in
               ("start", "risky", "safe", "junction", "gate", "exit", "cover", "trap")}
    def make(id, source, target, seconds, *, mode="travel", goal=None, requires=()):
        return Edge(id, source, target, id, seconds, 0., 1., requires, mode,
                    Confirmation(goal, 2) if goal else None, 12)
    edges = [make("direct", "start", "risky", 5),
             make("detour", "start", "safe", 5),
             make("direct-next", "risky", "junction", 5),
             make("detour-next", "safe", "junction", 8),
             make("press", "junction", "gate", 1, goal="b1"),
             make("exit", "gate", "exit", 2, requires=("b1",)),
             make("short-but-skips-press", "junction", "exit", .1),
             make("near", "start", "trap", 1, mode="escape"),
             make("far", "start", "cover", 3, mode="escape"),
             make("trap-return", "trap", "start", 1),
             make("cover-return", "cover", "start", 1)]
    graph = RouteGraph(None, "start", "exit", ("b1",), anchors,
                       {e.id: e for e in edges})
    sections = {a: i for i, a in enumerate(anchors)}
    forecast = {h: {"groups": [
        dict(version="synthetic", section=section, manual=False, mode=mode,
             window=window, status="ok", probability=.9 if section == sections["risky"] else .1,
             baseline=.2, train_attempts=15, train_censored=0)
        for section in sections.values() for mode in ("normal", "escape")
        for window in WINDOWS]} for h in HORIZONS}
    observer = ShadowObserver(graph, sections, FrozenForecast(
        forecast, frozen_at=80., source_attempts=("invented-train", "invented-eval")))
    s = Snapshot("demo", "two-paths", 100., 99.9, "start", sections["start"],
                 "synthetic", False, "normal", 90., position_confirmed=True,
                 confirmed_shelters=frozenset({"cover", "trap"}))
    variants = [s,
                replace(s, opportunity="trap-exit-exhausted", escape=True,
                        mode="escape", visits={"trap-return": 2}),
                replace(s, opportunity="shelter-unknown", escape=True,
                        mode="escape", confirmed_shelters=frozenset({"cover"})),
                replace(s, opportunity="position-stale", position_at=95.),
                replace(s, opportunity="chase", chase=True),
                replace(s, opportunity="no-alternate", blocked={"detour": 101.}),
                replace(s, opportunity="missing-support", version="missing"),
                replace(s, opportunity="all-blocked", blocked={"direct": 101., "detour": 101.}),
                replace(s, opportunity="wait-bound", wait_since=100.-WAIT_LIMIT)]
    decisions = [observer.observe(v) for v in variants]
    return dict(kind="synthetic_shadow_demo", decisions=decisions, summary=observer.report())


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", required=True,
                        help="run invented offline scenarios; never starts the game")
    parser.parse_args(argv)
    print(json.dumps(demo(), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
