"""Не поворачивать, пока не миновали ряд автоматов: счётчик ушёл вперёд за небольшой поворот (узлы 158 и 161, серии 30.12.2026)."""
import unittest
from types import SimpleNamespace

import numpy as np

from bot.route import SHORT_WAIT, STEP, Fix, Follower, Node

GRAY = np.full((360, 576), 90, np.uint8)
RUN = frozenset({"w", "shift"})
BEND, TURN = 15, 18          # небольшой поворот (21 градус) и крутой (55)


class World:
    """Бот на самом деле у узла real; кадр похож на этот узел, а на узлы за небольшим поворотом похож слабо."""

    def __init__(self, real, place, weak=0, wrong=None, smooth=True, seen=BEND):
        nodes = [Node(RUN, -147. if i < BEND else -126. if i < TURN else -71.) for i in range(40)]
        self.real, self.weak, self.wrong, self.seen = real, weak, wrong, seen
        route = SimpleNamespace(nodes=nodes, now=(None, True), match=self.match, drift=lambda _: None, known_dodge=lambda _: None,
                                locate=lambda _, at, behind=3, ahead=7: self.match(None, range(max(0, int(at) - behind), int(at) + ahead + 1)),
                                matcher=SimpleNamespace(pairs=lambda *_: None, prompted=lambda *_: False, prompts=lambda *_: False))
        self.f = Follower(route, start=0, smooth=smooth)
        self.f.place, self.f.heading, self.f.best, self.f.floor = place, -126., place, BEND

    def match(self, now, span):
        node = int(self.real) if self.wrong is None else self.wrong
        if self.f.heading > -110:                # повернулись: старых узлов не видно
            return None
        if node in span:
            return Fix(node, 45, self.f.route.nodes[node].heading - self.f.heading, 1.0)
        return Fix(self.seen, self.weak, 0., 1.0 if self.seen == BEND else 1.1) if self.weak and self.seen in span else None

    def turned(self, limit=5.):
        """(секунд до поворота, где бот был на самом деле)."""
        for i in range(int(limit / .1)):
            command = self.f.step(GRAY, 10 + i * .1)
            if self.f.heading > -110:
                return i * .1, self.real
            self.real += .1 / STEP * ("w" in command.hold)
        return limit, self.real


class EarlyTurnTest(unittest.TestCase):
    def test_keeps_walking_until_the_corner(self):
        for weak in (0, 20):
            for smooth in (True, False):
                for real in (12., 13., 14.):
                    with self.subTest(weak=weak, smooth=smooth, real=real):
                        _, where = World(real, TURN - .1, weak, smooth=smooth).turned()
                        self.assertGreater(where, TURN - 2)
                        self.assertLess(where, TURN + 2)

    def test_on_time_turn_is_not_delayed(self):
        for smooth in (True, False):
            seconds, _ = World(TURN - 1., TURN - .1, smooth=smooth).turned()
            self.assertLess(seconds, .5)

    def test_slightly_better_old_view_does_not_delay_the_turn(self):
        """Соседние узлы похожи: у поворотов 98 и 108 старый узел чуть лучше и при верном счёте."""
        seconds, _ = World(13., TURN - .1, weak=45, seen=TURN - 1).turned()
        self.assertLess(seconds, .9)          # полсекунды отходит: проскочил угол

    def test_false_recognition_does_not_hold_forever(self):
        """Кадр всё время похож на старый узел: идём прямо не дольше SHORT_WAIT."""
        seconds, _ = World(12., TURN - .1, wrong=13).turned()
        self.assertLess(seconds, SHORT_WAIT + 1)


if __name__ == "__main__":
    unittest.main()
