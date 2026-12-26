import time
import unittest

import numpy as np

from bot.enemies import Enemy, Watcher, chaser, decode

NAMES = ["chica", "monty", "guard"]


def output(*rows):
    """rows: (cx, cy, w, h, класс, уверенность) в точках входа сети."""
    out = np.zeros((1, 7, 10), np.float32)
    for i, (cx, cy, w, h, kind, sure) in enumerate(rows):
        out[0, :4, i], out[0, 4 + kind, i] = (cx, cy, w, h), sure
    return out


class DecodeTest(unittest.TestCase):
    def test_nothing(self):
        self.assertEqual(decode(output(), NAMES), [])

    def test_unsure_is_ignored(self):
        self.assertEqual(decode(output((256, 160, 50, 100, 0, .3)), NAMES), [])

    def test_centre_and_height(self):
        enemy, = decode(output((256, 160, 50, 160, 1, .9)), NAMES)
        self.assertEqual(enemy.name, "monty")
        self.assertAlmostEqual(enemy.angle, 0, places=4)
        self.assertAlmostEqual(enemy.height, .5, places=4)

    def test_right_is_positive(self):
        enemy, = decode(output((500, 160, 20, 40, 2, .9)), NAMES)
        self.assertGreater(enemy.angle, 40)

    def test_same_enemy_once_and_closest_first(self):
        found = decode(output((100, 160, 40, 80, 2, .8), (102, 161, 40, 80, 2, .7), (300, 160, 90, 200, 0, .6)), NAMES)
        self.assertEqual([e.name for e in found], ["chica", "guard"])


class ChaserTest(unittest.TestCase):
    def enemy(self, name="chica", sure=.9, angle=0, height=.3):
        return Enemy(name, sure, angle, height, ())

    def test_who_to_run_from(self):
        good = self.enemy()
        self.assertIs(chaser([self.enemy("guard"), good], ("chica", "monty")), good)

    def test_ignored(self):
        for bad in (self.enemy("guard"), self.enemy(sure=.5), self.enemy(angle=40), self.enemy(height=.98), self.enemy(height=.05)):
            self.assertIsNone(chaser([bad], ("chica", "monty")))


class WatcherTest(unittest.TestCase):
    def wait(self, check):
        for _ in range(100):
            if check():
                return True
            time.sleep(.02)

    def test_reports_with_frame_time(self):
        class Fake:
            def look(self, image): return [image]
        watcher = Watcher(Fake())
        watcher.show("кадр", 7.0)
        self.assertTrue(self.wait(lambda: watcher.seen == (7.0, ["кадр"])))
        watcher.close()

    def test_failure_is_kept_not_raised(self):
        class Broken:
            def look(self, image): raise RuntimeError("нет")
        watcher = Watcher(Broken())
        watcher.show(1, 1.0)
        self.assertTrue(self.wait(lambda: watcher.error))
        watcher.close()


if __name__ == "__main__":
    unittest.main()
