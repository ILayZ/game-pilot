import io
import json
import unittest
from unittest import mock
import urllib.error

from PIL import Image

from bot.state import Scene, Side, Threat, View
from bot import strategist
from bot.strategist import look, parse

IMAGE = Image.new("RGB", (1152, 720))


def answer(**changes):
    return json.dumps({"scene": "play", "threat": "none", "near": False, "open": "center"} | changes)


class Parse(unittest.TestCase):
    def test_clear_and_threat(self):
        self.assertEqual(parse(answer(open="left"), 7), View(7, Scene.PLAY, None, Side.LEFT))
        self.assertIsNone(parse(answer(open="none"), 7).open_side)
        self.assertEqual(parse(answer(threat="right", near=True), 7).threat, Threat(Side.RIGHT, True))

    def test_threat_is_kept_while_hiding_and_dropped_outside_the_world(self):
        self.assertIsNotNone(parse(answer(scene="hiding", threat="left"), 0).threat)
        self.assertIsNone(parse(answer(scene="watch", threat="left"), 0).threat)

    def test_objective_and_tab(self):
        view = parse(answer(scene="watch", tab="tasks", objective=" Починить голову робота "), 0)
        self.assertEqual((view.tab, view.objective), ("tasks", "Починить голову робота"))
        self.assertIsNone(parse(answer(objective=None), 0).objective)

    def test_bad_answers_are_rejected(self):
        for text in ("", "LEFT", "[]", answer(scene="battle"), answer(threat="behind"),
                     answer(threat=None), answer(threat="left", near="yes"), answer(open="up"), answer(objective=5)):
            with self.subTest(text), self.assertRaises(ValueError):
                parse(text, 0)


class LookNeverRaises(unittest.TestCase):
    def test_good_answer(self):
        result = look(IMAGE, 3, "?", post=lambda body, timeout: answer())
        self.assertEqual((result.view.taken_at, result.error), (3, None))

    def test_errors_become_results(self):
        def http(*_): raise urllib.error.HTTPError("u", 429, "quota", {}, io.BytesIO(b"slow down"))
        def slow(*_): raise TimeoutError("timed out")
        for post, text in ((http, "429"), (slow, "timed out"), (lambda *_: "oops", "JSON")):
            with self.subTest(text):
                result = look(IMAGE, 0, "?", post=post)
                self.assertIsNone(result.view)
                self.assertIn(text, result.error)


class DailyLimits(unittest.TestCase):
    def test_moves_to_the_next_model_and_then_stops(self):
        def post(body, timeout):
            asked.append(body["model"])
            raise urllib.error.HTTPError("u", 429, "q", {}, io.BytesIO(b"GenerateRequestsPerDayPerProjectPerModel"))
        asked = []
        with mock.patch.object(strategist, "spent", set()):
            for _ in range(3):
                result = look(IMAGE, 0, "?", post=post)
            self.assertEqual(asked, strategist.MODELS)
            self.assertIn("DailyLimit", result.error)


if __name__ == "__main__":
    unittest.main()
