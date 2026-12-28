"""Versioned, opt-in graph of previously taught directed route segments.

No game input and no inference at load time. An anchor is a named junction:
its visual references are the incident segments' first/last recorded frames.
The planner must still establish visual agreement before each transition.
"""
from collections import deque
from dataclasses import dataclass
import argparse
import json
import math
from pathlib import Path, PurePosixPath
import re
from types import MappingProxyType

import cv2
import numpy as np


class GraphError(ValueError):
    """Invalid graph configuration; safe to show before game control starts."""


GRAPH_FILE = "graph.json"
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")


def _fail(where, why):
    raise GraphError(f"graph: {where}: {why}")


def _object(value, required, optional, where):
    if not isinstance(value, dict) or set(value) - required - optional or required - set(value):
        _fail(where, f"invalid/missing fields (expected {sorted(required)}; optional {sorted(optional)})")
    return value


def _identifier(value, where):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        _fail(where, "invalid identifier")
    return value


def _list(value, where):
    if not isinstance(value, list):
        _fail(where, "expected list")
    return value


def _number(value, lower, upper, where, *, positive=False):
    if type(value) not in (int, float) or not lower <= value <= upper or not math.isfinite(value) or positive and value == 0:
        _fail(where, f"expected {'positive ' if positive else ''}number in [{lower}, {upper}]")
    return float(value)


def _ids(value, where):
    result = tuple(_identifier(i, where) for i in _list(value, where))
    if len(set(result)) != len(result):
        _fail(where, "duplicate identifier")
    return result


def _json(path, where):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                _fail(where, f"duplicate field {k!r}")
            result[k] = v
        return result
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        _fail(where, f"cannot read {path.name}: {exc}")


def _segment_path(root, value, where):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        _fail(where, "segment must be a relative POSIX directory")
    p = PurePosixPath(value)
    if p.is_absolute() or any(x in (".", "..", "") for x in value.split("/")):
        _fail(where, "segment must stay within the graph directory")
    resolved = root.joinpath(*p.parts).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_dir():
        _fail(where, "segment directory missing or outside graph directory")
    return resolved


def _inside(path, parent, where):
    if not path.resolve().is_relative_to(parent):
        _fail(where, "file outside segment directory")
    return path


def _read_nodes(folder, where):
    """Validate route.json and every referenced frame, without caching or SIFT."""
    from .route import SIZE
    if (folder / GRAPH_FILE).exists():
        _fail(where, "nested graph in segment")
    nodes = _list(_json(_inside(folder / "route.json", folder, where), where), where)
    if len(nodes) < 2:
        _fail(where, "segment must contain at least two nodes")
    for i, node in enumerate(nodes):
        loc = f"{where} node {i}"
        _object(node, {"hold", "heading"}, {"tap", "after"}, loc)
        _ids(node["hold"], loc + " hold")
        _number(node["heading"], -1e9, 1e9, loc + " heading")
        _number(node.get("after", 0), 0, 1e9, loc + " after")
        if node.get("tap") is not None:
            _identifier(node["tap"], loc + " tap")
        frame = _inside(folder / f"{i:04d}.jpg", folder, loc)
        try:
            raw = np.fromfile(frame, np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if len(raw) else None
        except (OSError, cv2.error):
            image = None
        if image is None or image.shape != SIZE[::-1]:
            _fail(loc, "frame missing, corrupt or wrong size")
    return nodes


@dataclass(frozen=True)
class Anchor:
    id: str
    safe_wait: bool


@dataclass(frozen=True)
class Confirmation:
    goal: str
    node: int


@dataclass(frozen=True)
class Edge:
    id: str
    source: str
    target: str
    segment: Path
    seconds: float
    risk: float
    confidence: float
    requires: tuple[str, ...]
    mode: str
    confirmation: Confirmation | None
    node_count: int


class RouteGraph:
    def __init__(self, folder, start, finish, required_goals, anchors, edges):
        self.folder = folder
        self.start, self.finish = start, finish
        self.required_goals = required_goals
        self.anchors = MappingProxyType(anchors)
        self.edges = MappingProxyType(edges)

    @classmethod
    def load(cls, folder):
        root = Path(folder).resolve()
        data = _object(_json(_inside(root / GRAPH_FILE, root, GRAPH_FILE), GRAPH_FILE),
                       {"version", "start", "finish", "required_goals", "anchors", "edges"}, set(), GRAPH_FILE)
        if type(data["version"]) is not int or data["version"] != 1:
            _fail("version", "only version 1 is supported")
        anchors, edges, folders = {}, {}, set()
        goals = _ids(data["required_goals"], "required_goals")
        for a in _list(data["anchors"], "anchors"):
            _object(a, {"id", "safe_wait"}, set(), "anchor")
            id = _identifier(a["id"], "anchor id")
            if id in anchors:
                _fail(id, "duplicate anchor")
            if type(a["safe_wait"]) is not bool:
                _fail(id, "safe_wait must be boolean")
            anchors[id] = Anchor(id, a["safe_wait"])
        start, finish = (_identifier(data[k], k) for k in ("start", "finish"))
        if start not in anchors or finish not in anchors or start == finish:
            _fail("start/finish", "invalid endpoints")
        owners = set()
        for e in _list(data["edges"], "edges"):
            _object(e, {"id", "source", "target", "segment", "seconds", "risk", "confidence", "requires", "mode"},
                    {"confirms"}, "edge")
            id = _identifier(e["id"], "edge id")
            if id in edges:
                _fail(id, "duplicate edge")
            src, dst = (_identifier(e[k], f"{id} endpoint") for k in ("source", "target"))
            if src not in anchors or dst not in anchors or src == dst:
                _fail(id, "invalid endpoint")
            folder = _segment_path(root, e["segment"], id + " segment")
            if folder in folders:
                _fail(id, "duplicate segment reference")
            folders.add(folder)
            nodes = _read_nodes(folder, id)
            seconds = _number(e["seconds"], 0, 3600, id + " seconds", positive=True)
            risk = _number(e["risk"], 0, 1, id + " risk")
            confidence = _number(e["confidence"], 0, 1, id + " confidence", positive=True)
            requires = _ids(e["requires"], id + " requires")
            if set(requires) - set(goals):
                _fail(id, "requires unknown goal")
            mode = e["mode"]
            if mode not in ("travel", "escape"):
                _fail(id, "mode must be travel or escape")
            confirm = None
            if "confirms" in e:
                c = _object(e["confirms"], {"goal", "node"}, set(), id + " confirms")
                name = _identifier(c["goal"], id + " goal")
                i = c["node"]
                if name not in goals or name in owners:
                    _fail(id, "unknown or duplicate goal owner")
                if type(i) is not int or not 0 <= i < len(nodes):
                    _fail(id, "confirmation node out of range")
                if nodes[i].get("tap") != "e":
                    _fail(id, "confirmation node must have e tap")
                if mode == "escape":
                    _fail(id, "escape cannot confirm a required goal")
                confirm = Confirmation(name, i)
                owners.add(name)
            # Graph v1 is deliberately conservative: no untracked E presses.
            if [i for i, n in enumerate(nodes) if n.get("tap") == "e"] != ([] if confirm is None else [confirm.node]):
                _fail(id, "unmapped e tap (each graph segment allows only its declared goal)")
            edges[id] = Edge(id, src, dst, folder, seconds, risk, confidence, requires, mode, confirm, len(nodes))
        if owners != set(goals):
            _fail("required_goals", "unreachable/undefined goals")
        graph = cls(root, start, finish, goals, anchors, edges)
        graph._validate_reachability()
        return graph

    def _travel(self, start, done):
        """States (anchor, confirmed goals) reachable by travel. Goals go in order; the finish ends a path."""
        seen, queue = {(start, done)}, deque([(start, done)])
        while queue:
            anchor, n = queue.popleft()
            if anchor == self.finish:
                continue
            for edge in self.edges.values():
                if edge.source != anchor or edge.mode != "travel" or not set(edge.requires) <= set(self.required_goals[:n]):
                    continue
                m = n
                if edge.confirmation:
                    if n >= len(self.required_goals) or edge.confirmation.goal != self.required_goals[n]:
                        continue
                    m += 1
                if (state := (edge.target, m)) not in seen:
                    seen.add(state)
                    queue.append(state)
        return seen

    def _validate_reachability(self):
        end = (self.finish, len(self.required_goals))
        states = self._travel(self.start, 0)
        if end not in states:
            _fail("required_goals", "unreachable ordered goals or finish using travel segments")
        # A shelter without a taught way out is a trap, whenever the bot may run there.
        for edge in self.edges.values():
            if edge.mode != "escape":
                continue
            for anchor, n in sorted(states):
                if (anchor == edge.source and set(edge.requires) <= set(self.required_goals[:n])
                        and end not in self._travel(edge.target, n)):
                    _fail(edge.id, f"escape has no way back to the finish with {n} confirmed goals")

    def segment(self, edge_id, matcher):
        from .route import Route
        return Route(self.edges[edge_id].segment, matcher)


def load_route(folder, matcher):
    from .route import Route
    if (Path(folder) / GRAPH_FILE).exists():
        return RouteGraph.load(folder)
    return Route(folder, matcher)


def main():
    parser = argparse.ArgumentParser(description="Validate a taught branching route without game input")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        graph = RouteGraph.load(args.folder)
    except GraphError as exc:
        parser.error(str(exc))
    print(f"Valid graph: {len(graph.anchors)} anchors, {len(graph.edges)} edges, {len(graph.required_goals)} ordered goals")


if __name__ == "__main__":
    main()
