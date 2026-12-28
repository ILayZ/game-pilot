"""Directed graph playback; synthetic visual fixes and clock, no game input."""
from types import SimpleNamespace
import unittest

from bot.graph_playback import GraphRun, GraphRoutes, plan
from bot.route import Fix
from bot.route_graph import Anchor, Confirmation, Edge, RouteGraph


class FakeRoute:
    nodes = [None] * 12

    def __init__(self, src, dst):
        self.src, self.dst = src, dst

    def locate(self, gray, around, behind, ahead):
        if gray == (self.src if around == 0 else self.dst):
            return Fix(around, 30, 0, 1)
        if gray == "weak":
            return Fix(around, 14, 0, 1)
        return None


def make_graph():
    anchors = {a: Anchor(a, a == "hide") for a in ("start", "junction", "gate", "exit", "hide")}
    def edge(id, src, dst, seconds, requires=(), confirms=None, mode="travel"):
        return Edge(id, src, dst, id, seconds, .0, 1., requires, mode,
                    Confirmation(confirms, 6) if confirms else None, 12)
    edges = {e.id: e for e in (
        edge("main", "start", "junction", 2),
        edge("detour", "start", "junction", 4),
        edge("goal", "junction", "gate", 1, confirms="b1"),
        edge("shortcut", "junction", "exit", .1), # never complete without b1
        edge("finish", "gate", "exit", 2, requires=("b1",)),
        edge("escape", "start", "hide", 1, mode="escape"),
        edge("return", "hide", "start", 1),
    )}
    graph = RouteGraph(None, "start", "exit", ("b1",), anchors, edges)
    return GraphRoutes(graph, {e.id: FakeRoute(e.source, e.target) for e in edges.values()})


class GraphPlaybackTest(unittest.TestCase):
    def setUp(self):
        self.routes = make_graph()
        self.events = []
        self.run = GraphRun(self.routes, lambda k, **d: self.events.append((k,d)))

    def start(self, frame, time):
        result = self.run.next_edge(frame, time)
        return result.id if result else None

    def finish(self, frame, time, confirmed=()):
        return self.run.arrive(frame, time, set(confirmed))

    def test_clear_and_blocked_compare_same_graph(self):
        self.assertEqual(self.start("start", 0), "main")
        self.assertTrue(self.finish("junction", 2))
        self.assertEqual(self.start("junction", 2), "goal")
        self.assertTrue(self.finish("gate", 3, {6}))
        self.assertEqual(self.start("gate", 3), "finish")
        self.assertTrue(self.finish("exit", 5))
        self.assertTrue(self.run.done)
        clear = sum(e[1]["seconds"] for e in self.events if e[0] == "graph_edge")
        self.setUp()
        self.assertEqual(self.start("start", 0), "main")
        self.assertTrue(self.run.abandon("start", 1, touched=False))
        self.assertEqual(self.start("start", 1), "detour")
        self.assertTrue(self.finish("junction", 5))
        self.assertEqual(self.start("junction", 5), "goal")
        self.assertTrue(self.finish("gate", 6, {6}))
        self.assertEqual(self.start("gate", 6), "finish")
        self.assertTrue(self.finish("exit", 8))
        self.assertTrue(self.run.done)
        blocked = sum(e[1]["seconds"] for e in self.events if e[0] == "graph_edge")
        self.assertEqual((clear, blocked), (5, 9))

    def test_visual_agreement_before_switching_and_arrival(self):
        self.assertIsNone(self.start("weak", 0))
        self.assertIsNone(self.start("junction", 1))
        self.assertEqual(self.start("start", 2), "main")
        self.assertFalse(self.finish("weak", 3))
        self.assertEqual(self.run.anchor, "start")
        self.assertTrue(self.finish("junction", 4))

    def test_unconfirmed_goal_cannot_be_bypassed(self):
        self.start("start", 0)
        self.finish("junction", 2)
        self.assertEqual(self.start("junction", 2), "goal")
        self.assertFalse(self.finish("gate", 4))
        self.assertIsNotNone(self.run.failure)
        self.assertFalse(self.run.done)
        self.assertEqual(self.run.confirmed, ())

    def test_escape_wait_and_return_to_original_goal(self):
        self.run.observe_threat(0, True)
        self.assertEqual(self.start("start", 0), "escape")
        self.assertTrue(self.finish("hide", 1))
        self.run.observe_threat(2, False)
        self.assertIsNone(self.start("hide", 2))
        for k in range(1, 11):
            self.run.observe_threat(2 + .5*k, False)
        self.run.observe_threat(7.1, False)
        self.assertEqual(self.start("hide", 7.1), "return")
        self.assertTrue(self.finish("start", 8.1))
        self.assertEqual(self.start("start", 8.1), "main")
        self.assertFalse(self.run.done)

    def test_no_replan_from_unknown_location_or_pending_press(self):
        self.start("start", 0)
        self.assertFalse(self.run.abandon("weak", 3, touched=False))
        self.assertIsNotNone(self.run.failure)
        self.setUp()
        self.start("start", 0)
        self.assertFalse(self.run.abandon("start", 3, touched=True))
        self.assertIsNotNone(self.run.failure)

    def test_all_blocked_timeout_and_no_repeat_loop(self):
        self.start("start", 0)
        self.run.abandon("start", 1, touched=False)
        self.start("start", 1)
        self.run.abandon("start", 2, touched=False)
        self.assertIsNone(self.start("start", 2))
        self.assertIsNone(self.start("start", 15))
        self.assertIsNotNone(self.run.failure)
        self.assertIsNone(self.start("start", 100))

    def test_escape_loop_bound_and_deterministic_tie(self):
        self.assertEqual([x.id for x in plan(self.routes.graph, "start", (), {}, 0, {})],
                         ["main", "goal", "finish"])
        self.assertEqual([x.id for x in plan(self.routes.graph, "start", (), {}, 0, {"main": 2})],
                         ["detour", "goal", "finish"])
        for i in range(2):
            t = i * 10
            self.run.observe_threat(t, True)
            self.assertEqual(self.start("start", t), "escape")
            self.finish("hide", t+1)
            self.run.observe_threat(t+2, False)
            self.start("hide", t+2)
            for k in range(1, 11):
                self.run.observe_threat(t+2+.5*k, False)
            self.run.observe_threat(t+7.1, False)
            self.assertEqual(self.start("hide", t+7.1), "return")
            self.finish("start", t+8.1)
        self.run.observe_threat(20, True)
        self.assertIsNone(self.start("start", 20))
        self.assertIsNone(self.start("start", 33))
        self.assertIsNotNone(self.run.failure)

    def seen_once(self):
        """An enemy flashes on the way to the junction."""
        self.start("start", 0)
        self.run.observe_threat(1, True)

    def test_threat_without_a_taught_escape_goes_on_with_the_mission(self):
        self.seen_once()
        self.finish("junction", 2)
        self.assertEqual(self.start("junction", 2), "goal")
        self.assertIsNone(self.run.failure)

    def test_threat_is_forgotten_after_a_long_calm(self):
        self.run.observe_threat(0, True)
        for k in range(1, 13):
            self.run.observe_threat(.5 * k, False)
        self.assertEqual(self.start("start", 6), "main")

class RealAnchorTest(unittest.TestCase):
    def test_graph_uses_actual_sift_endpoint_images(self):
        import json
        from pathlib import Path
        import tempfile
        import numpy as np
        from bot.route import Matcher, Node, Route
        from tests.test_route import view
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Route.save(root / "segment",
                       [Node(frozenset("w"), 6*i, None, view(6*i)) for i in range(11)])
            (root / "graph.json").write_text(json.dumps({
                "version":1,"start":"a","finish":"z","required_goals":[],
                "anchors":[{"id":"a","safe_wait":False},{"id":"z","safe_wait":False}],
                "edges":[{"id":"one","source":"a","target":"z","segment":"segment",
                          "seconds":2,"risk":0,"confidence":1,"requires":[],"mode":"travel"}]
            }), encoding="utf-8")
            routes = GraphRoutes.load(RouteGraph.load(root), Matcher())
            run = GraphRun(routes, lambda *a, **k: None)
            black = np.zeros_like(view(0))
            self.assertIsNone(run.next_edge(black, 0))
            self.assertEqual(run.next_edge(view(0), 1).id, "one")
            self.assertFalse(run.arrive(black, 2, set()))
            self.assertTrue(run.arrive(view(60), 3, set()))
            self.assertTrue(run.done)


class GraphSessionTest(unittest.TestCase):
    """Check graph integration at the actual Session.step entry point."""
    def setUp(self):
        from dataclasses import replace
        from unittest.mock import patch, Mock
        import numpy as np
        import play
        from bot.game import Hands
        from bot.profile import load
        from tests.test_game import Fake

        self.play, self.now = play, 0.
        self.routes = make_graph()
        self.frame = "start"
        self.window = SimpleNamespace(focused=lambda: True, grab=lambda: np.zeros((720, 1152, 3), np.uint8))
        self.hands = Hands(Fake(), self.window.focused, 1)
        self.profile = replace(load("fnaf"), enemies_model=None, hide_template=None, exit_template=None)
        self.events = []
        self.enterContext(patch.object(play, "small", side_effect=lambda image: self.frame))
        self.clock = self.enterContext(patch.object(play, "time"))
        self.clock.monotonic.side_effect=lambda: self.now
        def follower(route, *args, **kwargs):
            return SimpleNamespace(route=route, done=False, lost=False, failure=None, key_node=None,
                                   check=None, asked=None, history=SimpleNamespace(
                                       pending=set(), held=set(), confirmed=set(), skipped=set(), tries={}))
        self.enterContext(patch.object(play, "Follower", side_effect=follower))
        self.session = play.Session(self.profile, self.window, self.hands,
                                    lambda k, **d: self.events.append((k,d)),
                                    route=self.routes, offline=True)
        self.session.observer.over = Mock(return_value=False)

    def test_graph_transitions_release_and_finish_only_after_confirmation(self):
        from bot.motor import Command
        s = self.session
        self.assertTrue(s.step())
        self.assertEqual(s.graph.active.id, "main")
        self.hands.apply(Command(frozenset("w")))
        s.follower.lost = True
        self.now = 1.
        self.assertTrue(s.step())
        self.assertFalse(self.hands.down)
        self.assertTrue(s.step())
        self.assertEqual(s.graph.active.id, "detour")
        s.follower.done = True
        self.frame = "junction"
        self.now = 5.
        self.assertTrue(s.step())
        self.assertTrue(s.step())
        self.assertEqual(s.graph.active.id, "goal")
        s.follower.done = True
        s.follower.history.confirmed.add(6)
        self.frame = "gate"
        self.now = 6.
        self.assertTrue(s.step())
        self.assertTrue(s.step())
        self.assertEqual(s.graph.active.id, "finish")
        s.follower.done = True
        self.frame = "exit"
        self.now = 8.
        self.assertFalse(s.step())
        self.assertTrue(s.graph.done)
        self.assertEqual(s.graph.confirmed, ("b1",))
        self.assertFalse(self.hands.down)

    def test_graph_wait_timeout_releases_controls(self):
        from bot.motor import Command
        self.frame = "weak"
        self.hands.apply(Command(frozenset("w")))
        self.assertTrue(self.session.step())
        self.assertFalse(self.hands.down)
        self.now = 13
        self.assertFalse(self.session.step())
        self.assertEqual(self.session.graph.failure, "source_visual_mismatch_timeout")
        self.assertFalse(self.hands.down)

    def test_paused_graph_cannot_reset_goals_or_restart(self):
        self.assertTrue(self.session.step())
        h = self.session.history()
        self.assertEqual(h.failure, "paused_restart_required")
        resumed = self.play.Session(self.profile, self.window, self.hands, lambda *a, **k: None,
                                    route=self.routes, offline=True, history=h)
        self.assertIs(resumed.graph, h)
        self.assertFalse(resumed.step())
        self.assertFalse(self.hands.down)

    def test_safe_wait_needs_continuous_fresh_clears(self):
        run = self.session.graph
        run.observe_threat(0, True)
        run.next_edge("start", 0)
        run.arrive("hide", 1, set())
        run.observe_threat(2, False)
        run.next_edge("hide", 2)
        run.observe_threat(7.5, False)  # outage between the two detector results
        self.assertIsNone(run.next_edge("hide", 7.5))


if __name__ == "__main__":
    unittest.main()
