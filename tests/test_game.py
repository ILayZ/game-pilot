import ctypes
import unittest

from bot.game import SCAN, Hands, _Input
from bot.motor import Command, Motor
from bot.profile import load, names


class Fake:
    def __init__(self): self.sent = []
    def key(self, name, pressed): self.sent.append((name, pressed))
    def move(self, dx): self.sent.append(dx)


class HandsTest(unittest.TestCase):
    def setUp(self):
        self.ok, self.fake = True, Fake()
        self.hands = Hands(self.fake, lambda: self.ok, 2.0)

    def test_presses_only_changes_and_taps_once(self):
        walk = frozenset({"w"})
        for command in (Command(walk), Command(walk), Command(walk, "e"), Command(walk)):
            self.hands.apply(command)
        self.assertEqual(self.fake.sent, [("w", True), ("e", True), ("e", False)])

    def test_everything_is_released_when_input_is_not_allowed(self):
        self.hands.apply(Command(frozenset({"w", "shift"})))
        self.ok, self.fake.sent = False, []
        self.assertFalse(self.hands.apply(Command(frozenset({"w"}), "e", 10)))
        self.assertEqual(sorted(self.fake.sent), [("shift", False), ("w", False)])

    def test_turn_keeps_fractions_and_is_sent_whole(self):
        for _ in range(10):
            self.hands.apply(Command(turn=0.6))
        self.assertEqual(sum(self.fake.sent), 12)
        self.fake.sent.clear()
        self.hands.apply(Command(turn=1000))
        self.assertEqual(self.fake.sent, [200] * 10)        # ничего не остаётся на потом: бот считает поворот сделанным
        self.fake.sent.clear()
        self.hands.apply(Command(turn=-130.2))
        self.assertEqual(self.fake.sent, [-200, -60])
        self.hands.release()
        self.fake.sent.clear()
        self.hands.apply(Command())
        self.assertEqual(self.fake.sent, [])

    def test_key_is_released_even_if_pressing_failed(self):
        def fail(name, pressed):
            if pressed:
                raise RuntimeError
            Fake.key(self.fake, name, pressed)
        self.fake.key = fail
        with self.assertRaises(RuntimeError):
            self.hands.apply(Command(frozenset({"w"})))
        self.hands.release()
        self.assertEqual(self.fake.sent, [("w", False)])

    def test_every_key_has_a_code_and_struct_matches_windows(self):
        for profile in map(load, names()):
            self.assertLessEqual(set(profile.taps.values()).union(*Motor(profile).hold.values()), set(SCAN))
        self.assertEqual(ctypes.sizeof(_Input), 40)   # размер INPUT в 64-битной Windows


if __name__ == "__main__":
    unittest.main()
