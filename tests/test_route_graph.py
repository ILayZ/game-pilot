"""GP-11: synthetic folders only, no recordings or game inputs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from bot.route import Matcher, Node, Route
from bot.route_graph import GraphError, RouteGraph, load_route


class GraphFormatTest(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.temp)
        self.image = np.full((360, 576), 44, np.uint8)
        self.data = {
            "version": 1, "start": "a", "finish": "z",
            "required_goals": ["b1"],
            "anchors": [{"id": a, "safe_wait": a == "s"} for a in ("a", "b", "s", "z")],
            "edges": [
                self.edge("main", "a", "b", goal="b1"),
                self.edge("escape", "a", "s", mode="escape"),
                self.edge("return", "s", "a"),
                self.edge("end", "b", "z", requires=["b1"]),
            ],
        }
        for edge in self.data["edges"]:
            Route.save(self.root / edge["segment"],
                       [Node(frozenset("w"), 0., None, self.image),
                        Node(frozenset(), 0., "e" if edge.get("confirms") else None, self.image)])

    @staticmethod
    def edge(id, src, dst, goal=None, requires=None, mode="travel"):
        return dict(id=id, source=src, target=dst, segment="segments/" + id,
                    seconds=1, risk=.2, confidence=.9, requires=requires or [], mode=mode,
                    **({"confirms": {"goal": goal, "node": 1}} if goal else {}))

    def load(self, data=None):
        (self.root / "graph.json").write_text(json.dumps(self.data if data is None else data), encoding="utf-8")
        return RouteGraph.load(self.root)

    def test_graph_loads_and_preserves_metadata(self):
        graph = self.load()
        self.assertEqual(graph.start, "a")
        self.assertEqual(graph.required_goals, ("b1",))
        self.assertEqual(graph.edges["main"].confirmation.node, 1)
        self.assertTrue(graph.anchors["s"].safe_wait)
        self.assertEqual(graph.edges["escape"].mode, "escape")
        self.assertEqual(graph.edges["end"].requires, ("b1",))
        self.assertEqual(len(graph.segment("main", Matcher()).nodes), 2)

    def test_legacy_load_unchanged(self):
        Route.save(self.root, [Node(frozenset("w"), 0., None, self.image),
                               Node(frozenset(), 5., "e", self.image, after=2)])
        old = Route(self.root, Matcher())
        current = load_route(self.root, Matcher())
        self.assertIsInstance(current, Route)
        self.assertEqual(old.signature, current.signature)
        self.assertEqual([(n.hold, n.heading, n.tap, n.after) for n in old.nodes],
                         [(n.hold, n.heading, n.tap, n.after) for n in current.nodes])

    def test_graph_is_never_silently_loaded_as_linear(self):
        Route.save(self.root, [Node(frozenset(), 0., None, self.image)])
        self.load()
        self.assertIsInstance(load_route(self.root, Matcher()), RouteGraph)
        with self.assertRaisesRegex(GraphError, "graph"):
            Route(self.root, Matcher())

    def test_invalid_graph_issues_are_diagnostic(self):
        for label, change in (
            ("endpoint", lambda d: d["edges"][0].update(target="missing")),
            ("segment", lambda d: d["edges"][0].update(segment="segments/missing")),
            ("requires", lambda d: d["edges"][0].update(requires=["missing"])),
            ("unreachable", lambda d: d["edges"][0].update(requires=["b1"])),
            ("confidence", lambda d: d["edges"][0].update(confidence=2)),
            ("seconds", lambda d: d["edges"][0].update(seconds=True)),
            ("node", lambda d: d["edges"][0]["confirms"].update(node=99)),
            ("tap", lambda d: d["edges"][0]["confirms"].update(node=0)),
            ("duplicate", lambda d: d["edges"].append(copy.deepcopy(d["edges"][0]))),
            ("unreachable", lambda d: d.update(finish="s")),
        ):
            with self.subTest(label=label):
                d = copy.deepcopy(self.data)
                change(d)
                with self.assertRaisesRegex(GraphError, label):
                    self.load(d)

    def test_rejects_missing_frame_and_path_escape(self):
        d = copy.deepcopy(self.data)
        d["edges"][0]["segment"] = "../outside"
        with self.assertRaisesRegex(GraphError, "segment"):
            self.load(d)
        (self.root / "segments/main/0001.jpg").unlink()
        with self.assertRaisesRegex(GraphError, "frame"):
            self.load()

    def test_escape_must_lead_back_to_the_finish(self):
        d = copy.deepcopy(self.data)
        d["edges"] = [e for e in d["edges"] if e["id"] != "return"]
        with self.assertRaisesRegex(GraphError, "escape.*no way back"):
            self.load(d)

    def test_escape_after_a_goal_must_keep_the_goal_and_finish(self):
        """From the shelter back to the start is not enough: the breaker there is already pressed."""
        d = copy.deepcopy(self.data)
        next(e for e in d["edges"] if e["id"] == "escape")["source"] = "b"
        with self.assertRaisesRegex(GraphError, "escape.*no way back"):
            self.load(d)
        next(e for e in d["edges"] if e["id"] == "return")["target"] = "b"
        self.load(d)

    def test_escape_cannot_confirm_goal(self):
        d = copy.deepcopy(self.data)
        d["edges"][0]["mode"] = "escape"
        with self.assertRaisesRegex(GraphError, "escape"):
            self.load(d)


if __name__ == "__main__":
    unittest.main()
