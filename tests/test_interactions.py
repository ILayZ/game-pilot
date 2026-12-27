import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from bot.route import Follower, Node, TAP_WAIT
from bot.interactions import Evidence, load_rules


def pair(kind):
    pre = np.random.default_rng(42).integers(50, 180, (360, 576), dtype=np.uint8)
    post = pre.copy()
    pre[100:160, 200:260] = 50
    region = post[100:160, 200:260]
    if kind == "breaker":
        region[35:55] = 230
    elif kind == "door":
        region[:, 10:50] = 5
    else:
        region[5:25, 5:55] = 220
    return pre, post


class InteractionTest(unittest.TestCase):
    def make(self, kind="breaker"):
        before, after = pair(kind)
        matcher = SimpleNamespace(prompted=Mock(return_value=True), prompts=lambda _: True,
                                  compare=lambda *_: None)
        rule = Evidence(kind, before, after, (200, 100, 260, 160), (10, 10, 80, 80))
        r = SimpleNamespace(nodes=[Node(frozenset(), 0, "e", before)], matcher=matcher,
                            now=(None, True), locate=lambda *_: None, interactions={0: rule})
        return Follower(r, {"e": .4}, start=0), before, after

    def test_delayed_and_duplicate_feedback(self):
        for kind in ("breaker", "door", "dj"):
            with self.subTest(kind=kind):
                f, pre, post = self.make(kind)
                self.assertEqual(f.step(pre, 0).hold, {"e"})
                self.assertEqual(f.step(post, .3).hold, {"e"})
                self.assertFalse(f.step(pre, .41).hold)
                self.assertEqual(f.history.pending, {0})
                self.assertFalse(f.done)
                f.step(post, .41)
                self.assertFalse(f.history.confirmed)
                f.step(post, .7)
                self.assertEqual(f.history.confirmed, {0})
                self.assertFalse(f.history.pending)
                self.assertNotIn("e", f.step(post, .9).hold)
                self.assertTrue(f.done)

    def test_no_prompt_never_presses_blindly(self):
        f, pre, _ = self.make()
        f.route.matcher.prompted.return_value = False
        for t in (0, TAP_WAIT + .1):
            self.assertNotIn("e", f.step(pre, t).hold)
        self.assertTrue(f.failure)
        self.assertEqual(f.history.pending, {0})
        self.assertFalse(f.done)

    def test_ignored_input_exhausts_retries(self):
        f, pre, _ = self.make()
        presses = 0
        for i in range(150):
            cmd = f.step(pre, i * .5)
            presses += int("e" in cmd.hold)
            if f.failure:
                break
        self.assertEqual(presses, 3)
        self.assertFalse(cmd.hold)
        self.assertIn("breaker", f.failure)
        self.assertEqual(f.history.pending, {0})
        self.assertFalse(f.done)

    def test_camera_motion_wrong_target_and_prompt_loss(self):
        f, pre, post = self.make()
        f.step(pre, 0)
        f.step(pre, .5)
        f.route.matcher.prompted.return_value = False
        moved = post.copy()
        moved[:90] = 0
        for i, frame in enumerate([pre, moved, pair("dj")[1]], 1):
            f.step(frame, .5 + i * .1)
            self.assertFalse(f.history.confirmed)
            self.assertFalse(f.done)

    def test_escape_interrupts_hold_or_verification(self):
        for t in (.2, .8):
            f, pre, post = self.make()
            f.step(pre, 0)
            if t > .4:
                f.step(pre, .5)
            self.assertTrue(f.flee(t))
            self.assertNotIn("e", f.step(post, t).hold)
            self.assertEqual(f.history.pending, {0})
            self.assertFalse(f.history.confirmed)

    def test_load_local_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pre, post = pair("door")
            for name, image in (("before", pre), ("after", post)):
                cv2.imencode(".png", image)[1].tofile(root / (name + ".png"))
            cfg = {"0": {"kind": "door", "before": "before.png", "after": "after.png",
                         "opening": [200, 100, 260, 160], "anchor": [10, 10, 80, 80]}}
            (root / "interactions.json").write_text(json.dumps(cfg))
            self.assertTrue(load_rules(root)[0].matches(pre, post))
