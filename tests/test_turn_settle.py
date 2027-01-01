"""Картинка опаздывает сильнее обычного: быстрый поворот не должен уводить камеру мимо цели."""
import tempfile
import unittest

from bot.route import Follower, Matcher, Node, Route
from tests.test_route import view

TICKS = .05, .13, .08      # с: такты на ноутбуке неровные


class TurnSettleTest(unittest.TestCase):
    def drift(self, late):
        """Наибольшее расхождение настоящего курса и того, в котором уверен бот."""
        with tempfile.TemporaryDirectory() as folder:
            Route.save(folder, [Node(frozenset("w") if i > 1 else frozenset(), h, None, view(h))
                                for i, h in enumerate([0] + [54] * 7)])
            f = Follower(Route(folder, Matcher()), start=0)
        f.smooth, f.place, f.floor, f.heading = True, 1.0, 1, 0.0      # дошёл до поворота
        real, sent, worst, now = 0.0, [(-9.0, 0.0)], 0.0, 0.0
        for i in range(18):
            dt = TICKS[i % 3]
            command = f.step(view([h for t, h in sent if t <= now - late][-1]), now)
            parts = [(now + dt * (.35 + .15 * k), command.turn / 4) for k in range(4)] if command.turn else []
            if parts and command.smooth:
                f.reconcile_turn(command, parts, True)
            for t, turn in parts:
                real += turn
                sent.append((t, real))
            worst = max(worst, abs(real - f.heading))
            now += dt
        self.assertGreater(real, 45)         # поворот и правда сделан
        return worst

    def test_late_picture_does_not_add_turn(self):
        for late in (.11, .2, .28):
            with self.subTest(late=late):
                self.assertLess(self.drift(late), 8)


if __name__ == "__main__":
    unittest.main()
