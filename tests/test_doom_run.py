"""Проход в ViZDoom без самой ViZDoom: ввод, оценка и то, что координаты до бота не доходят."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2

import doom_run
from bot.game import Hands
from bot.motor import Command
from bot.route import Node, Route
from tests.test_route import view


class Panorama(doom_run.World):
    """Камера на месте: поворот настоящий, ходьба картинку не меняет."""
    def __init__(self):
        self.sent, self.game, self.pace = [], SimpleNamespace(make_action=self._act, new_episode=lambda: None), 12
        self.reset()

    def _act(self, action, tics):
        self.sent.append(action)

    def reset(self):
        self.heading = 0.0
        super().reset()
        self.sent.clear()

    def tick(self, tics):
        self.heading += self.dx / doom_run.SCALE
        super().tick(tics)

    def grab(self):
        return cv2.cvtColor(view(self.heading), cv2.COLOR_GRAY2BGR)


class DoomRunTest(unittest.TestCase):
    def test_hands_become_game_buttons(self):
        world = Panorama()
        hands = Hands(world, lambda: True, doom_run.SCALE)
        hands.apply(Command(frozenset({"w", "a"}), None, 15.0))
        world.tick(2)
        hands.apply(Command(frozenset({"s", "shift"})))
        world.tick(1)
        hands.release()
        world.tick(1)
        self.assertEqual([[12, -12, 15], [12, -12, 0], [-24, 0, 0], [0, 0, 0]], world.sent)

    def test_passing_through_the_zone_is_not_arrival(self):
        judge = doom_run.Judge(None, dict(centre=[0, 0], radius=10), [(0, 0), (100, 0)])
        for place in ((100, 0), (5, 0), (50, 30)):
            with mock.patch.object(doom_run, "position", return_value=place):
                judge.look()
        r = judge.report()
        self.assertFalse(r["goal"])
        self.assertEqual(58, r["distance"])
        with mock.patch.object(doom_run, "position", return_value=(6, 8)):
            judge.look()
        self.assertTrue(judge.report()["goal"])

    def run_bot(self, folder, place, seconds=20):
        world = Panorama()
        protocol = dict(seed=1, fov=90, tics=4, seconds=seconds, goal=dict(centre=[0, 0], radius=10))
        with mock.patch.object(doom_run, "position", side_effect=lambda w: place(w)):
            return doom_run.autonomous(world, protocol, folder, "turn:-30"), world.sent

    def test_bot_reaches_the_end_and_never_uses_the_true_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            Route.save(folder, [Node(frozenset({"w"}), 6 * i, None, view(6 * i)) for i in range(11)])
            (folder / "truth.json").write_text(json.dumps([[0, 0]]))
            there, sent = self.run_bot(folder, lambda w: (0, 0))
            away, same = self.run_bot(folder, lambda w: (w.tics * 7 % 90 + 50, -w.tics))
            self.assertEqual(("done", True), (there["end"], there["success"]))
            self.assertEqual(("done", False), (away["end"], away["success"]))      # бот считает, что дошёл, судья против
            self.assertEqual(sent, same)
            late, _ = self.run_bot(folder, lambda w: (0, 0), seconds=1)
            self.assertEqual(("timeout", False), (late["end"], late["success"]))   # стоит в зоне, но сам не закончил

    def test_a_crash_is_a_separate_outcome(self):
        with mock.patch.object(doom_run, "World", side_effect=RuntimeError("нет игры")):
            row = doom_run.attempt((dict(), Path("x"), "bot", dict(name="1", kind="k", before="")))
        self.assertEqual(("error", False), (row["end"], row["success"]))
        self.assertIn("не дошли сами: {'lost': 0, 'timeout': 0, 'error': 1}", next(doom_run.summary([row])))

    def test_protocol_fixes_twenty_different_starts(self):
        protocol = json.loads(doom_run.PROTOCOL.read_text(encoding="utf-8"))
        moved = [s["before"] for s in protocol["starts"] if s["before"]]
        self.assertEqual((20, 20), (len(moved), len(set(moved))))
        self.assertEqual((64, 64), (len(protocol["route"]), len(protocol["wad_sha256"])))


if __name__ == "__main__":
    unittest.main()
