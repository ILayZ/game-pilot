"""Deterministic graph navigation, independent of OS input and game detector."""
from dataclasses import dataclass
import heapq
import itertools
from types import MappingProxyType

from .route import RECOVERY_STRONG

BLOCK_SECONDS = 20.
WAIT_LIMIT = 12.
CALM_SECONDS = 5.
FRESH_THREAT = .6
MAX_EDGE_ATTEMPTS = 2
MAX_REPLANS = 4


def costs(edge):
    """Seconds plus conservative time-equivalent risk/uncertainty penalties."""
    return dict(seconds=edge.seconds, risk_cost=edge.seconds * edge.risk * 2,
                confidence_cost=edge.seconds * (1 - edge.confidence))


def plan(graph, anchor, confirmed, blocked, now, visits, *, escape=False):
    """Dijkstra on (anchor, ordered prefix), excluding exhausted edges."""
    prefix = graph.required_goals
    if tuple(confirmed) != prefix[:len(confirmed)]:
        return None
    counter = itertools.count()
    initial = (anchor, len(confirmed))
    queue = [(0., (), next(counter), initial, ())]
    best = {}
    while queue:
        cost, ids, _, (here, n), path = heapq.heappop(queue)
        state = here, n
        if state in best:
            continue
        best[state] = cost
        if escape:
            if graph.anchors[here].safe_wait:
                return list(path)
        elif here == graph.finish:
            if n == len(prefix):
                return list(path)
            continue
        for edge in sorted(graph.edges.values(), key=lambda e: e.id):
            if (edge.source != here or edge.mode != ("escape" if escape else "travel")
                    or blocked.get(edge.id, float("-inf")) > now
                    or visits.get(edge.id, 0) >= MAX_EDGE_ATTEMPTS
                    or not set(edge.requires) <= set(prefix[:n])):
                continue
            m = n
            if edge.confirmation:
                # A confirmed breaker is never pressed again on a detour.
                if n == len(prefix) or edge.confirmation.goal != prefix[n]:
                    continue
                m += 1
            if (edge.target, m) not in best:
                heapq.heappush(queue, (cost + sum(costs(edge).values()), ids + (edge.id,),
                                      next(counter), (edge.target, m), path + (edge,)))
    return None


@dataclass(frozen=True)
class GraphRoutes:
    graph: object
    routes: dict

    @classmethod
    def load(cls, graph, matcher):
        # Preload every segment before the user arms controls. No disk/SIFT
        # initialization during a graph transition.
        return cls(graph, MappingProxyType({id: graph.segment(id, matcher) for id in graph.edges}))


class GraphRun:
    """One bounded attempt. Completion requires both screen proof and goals."""
    def __init__(self, routes, log):
        self.routes, self.graph, self.log = routes, routes.graph, log
        self.anchor, self.confirmed = self.graph.start, ()
        self.active, self.done, self.failure = None, False, None
        self.edge_started = None
        self.blocked, self.visits, self.replans = {}, {}, 0
        self.wait_since, self.wait_reason = None, None
        self.escaping, self.calm_since = False, None
        self.threat_at, self.threat = float("-inf"), None

    def stop(self, reason):
        if not self.failure:
            self.failure = reason
            self.log("graph_stop", anchor=self.anchor, reason=reason,
                     confirmed=list(self.confirmed), replans=self.replans)
        return False

    def observe_threat(self, now, threat):
        """Only fresh visual detector observations; never use audio direction."""
        if threat is not False or self.threat is not False or not 0 <= now - self.threat_at <= FRESH_THREAT:
            self.calm_since = None
        self.threat_at, self.threat = now, threat
        if threat is True:
            self.escaping, self.calm_since = True, None
        elif threat is False and self.calm_since is None:
            self.calm_since = now

    def _calm(self, now):
        return (self.threat is False and 0 <= now - self.threat_at <= FRESH_THREAT
                and self.calm_since is not None and now - self.calm_since >= CALM_SECONDS)

    def _wait(self, now, reason):
        if self.wait_since is None:
            self.wait_since = now
        if self.wait_reason != reason:
            self.wait_reason = reason
            self.log("graph_wait", anchor=self.anchor, reason=reason)
        if now - self.wait_since >= WAIT_LIMIT:
            self.stop(reason + "_timeout")
        return None

    def _reset_wait(self):
        self.wait_since = self.wait_reason = None

    def _strong(self, edge, gray, end=False):
        route = self.routes.routes[edge.id]
        index = len(route.nodes) - 1 if end else 0
        fix = route.locate(gray, around=index, behind=0, ahead=0)
        return (fix is not None and fix.node == index and fix.points >= RECOVERY_STRONG
                and abs(fix.error) <= 15 and .85 <= fix.scale <= 1.15)

    def next_edge(self, gray, now):
        """Select but do not move until the exact first-frame anchor agrees."""
        if self.failure or self.done or self.active:
            return None
        if self.escaping and self.graph.anchors[self.anchor].safe_wait:
            if not self._calm(now):
                return self._wait(now, "safe_wait")
            self.escaping, self.calm_since = False, None
        elif self.escaping and self._calm(now):
            self.escaping = False       # the enemy was passed long ago on the previous edge
        # Without a taught escape from here the bot goes on: standing still beside an enemy is worse.
        # An escape that exists but is exhausted or blocked still ends in a bounded wait.
        escape = self.escaping and plan(self.graph, self.anchor, self.confirmed, {}, now, {}, escape=True) is not None
        path = plan(self.graph, self.anchor, self.confirmed, self.blocked, now,
                    self.visits, escape=escape)
        if not path:
            return self._wait(now, "no_eligible_path")
        edge = path[0]
        if not self._strong(edge, gray):
            return self._wait(now, "source_visual_mismatch")
        self.active, self.edge_started = edge, now
        self.visits[edge.id] = self.visits.get(edge.id, 0) + 1
        self.log("graph_edge", edge=edge.id, source=edge.source, target=edge.target,
                 reason="escape" if escape else ("replan" if self.replans else "mission"),
                 path=[e.id for e in path], replans=self.replans, attempt=self.visits[edge.id],
                 **costs(edge))
        self._reset_wait()
        return edge

    def expired(self, now):
        return self.active is not None and now - self.edge_started >= max(30., self.active.seconds * 3 + 30.)

    def arrive(self, gray, now, confirmed):
        """Do not advance the anchor or objective merely because a timer ended."""
        if self.failure or not self.active:
            return False
        edge = self.active
        if edge.confirmation and edge.confirmation.node not in confirmed:
            return self.stop("goal_not_confirmed")
        if not self._strong(edge, gray, end=True):
            self._wait(now, "target_visual_mismatch")
            return False
        if edge.confirmation:
            expected = self.graph.required_goals[len(self.confirmed):len(self.confirmed)+1]
            if expected != (edge.confirmation.goal,):
                return self.stop("unexpected_goal")
            self.confirmed += expected
        self.anchor, self.active = edge.target, None
        if self.escaping and self.graph.anchors[self.anchor].safe_wait:
            self.calm_since = now if self.threat is False and 0 <= now - self.threat_at <= FRESH_THREAT else None
        self.log("graph_arrived", edge=edge.id, anchor=self.anchor, confirmed=list(self.confirmed))
        self._reset_wait()
        if self.anchor == self.graph.finish:
            if self.confirmed != self.graph.required_goals:
                return self.stop("finish_before_goals")
            self.done = True
        return True

    def abandon(self, gray, now, *, touched):
        """A detour is allowed only from the visually re-established source."""
        if self.failure or not self.active:
            return False
        edge = self.active
        if touched:
            return self.stop("unresolved_interaction_on_edge")
        if not self._strong(edge, gray):
            return self.stop("lost_without_source_anchor")
        self.replans += 1
        if self.replans > MAX_REPLANS:
            return self.stop("replan_limit")
        self.blocked[edge.id] = now + BLOCK_SECONDS
        self.active = None
        self.log("graph_replan", edge=edge.id, reason="blocked_or_lost", anchor=self.anchor,
                 blocked_until=self.blocked[edge.id], replans=self.replans)
        self._reset_wait()
        return True
