import json
import unittest

import numpy as np

from bot.scan import FALLBACK, SHOTS, Scan, parse

ROOM = np.random.default_rng(0).integers(0, 200, (9, 14, 3), np.uint8).repeat(80, 0).repeat(83, 1)[:, :1152]


class ScanTest(unittest.TestCase):
    def go(self, degrees):
        """Прогнать обзор, вернуть, куда камера смотрит в конце относительно первого снимка."""
        asked, now, heading = [], 0.0, 0.0
        scan, shot_at = Scan(asked.append, now), []
        while not scan.done and now < 20:
            before = len(scan.shots)
            command = scan.step(np.roll(ROOM, int(heading) * 20, axis=1), now)
            if len(scan.shots) > before:
                shot_at.append(round(heading))
            heading += command.turn
            self.assertEqual(command.hold, frozenset())
            if asked and not scan.chosen:
                scan.answer(degrees)
            now += 0.05
        self.assertEqual((len(asked), asked[0].shape, shot_at), (1, (532, 1278, 3), [0, 60, 120, 180, 240, 300]))
        self.assertLess(now, 5)
        return round(heading) % 360

    def test_looks_around_once_and_turns_to_the_answer(self):
        self.assertEqual(self.go(78), 78)
        self.assertEqual(self.go(-18), 342)
        self.assertEqual(self.go(None), FALLBACK)

    def test_does_not_ask_when_the_camera_is_stuck(self):
        asked = []
        scan = Scan(asked.append, 0)
        for i in range(100):
            scan.step(ROOM, i / 20)
        self.assertEqual((asked, scan.stuck_camera, scan.done), ([], True, True))

    def test_answer_format(self):
        self.assertEqual(round(parse(json.dumps({"tile": 2, "x": 1000}))), 105)
        for bad in ("[]", "x", '{"tile": 0, "x": 5}', '{"tile": 7, "x": 5}', '{"tile": 1}', '{"tile": 1, "x": 1200}'):
            with self.subTest(bad), self.assertRaises(ValueError):
                parse(bad)


if __name__ == "__main__":
    unittest.main()
