"""Нажатие считается сделанным, только когда на него ответила игра."""
import unittest
import unittest.mock
from types import SimpleNamespace

import cv2
import numpy as np

from bot.profile import load
from bot.reflex import ReflexObserver
from bot.route import CONFIRM, TAP_WAIT, TRIES, Fix, Follower, Node
from tests import encounters

QUIET, TOLD = np.zeros((36, 58), np.uint8), np.full((36, 58), 255, np.uint8)     # ответа нет; ответ на экране
MOVED = np.full((36, 58), 2, np.uint8)       # надпись уже уехала в угол


def follower(prompted=True, history=None):
    route = history.route if history else SimpleNamespace(
        nodes=[Node(frozenset({"w"}), 0, "e" if i == 1 else None) for i in range(12)],
        now=(None, True), locate=lambda *_: Fix(1, 50, 0.0, 1.0), drift=lambda _: None,
        matcher=SimpleNamespace(prompts=lambda _: True, prompted=lambda *_: prompted, compare=lambda *_: None, pairs=lambda *_: None))
    return Follower(route, {"e": .4}, start=1, history=history, success=lambda gray: {0: 0, 2: 2}.get(int(gray[0, 0]), 1))


class InteractionTest(unittest.TestCase):
    def test_moves_on_only_after_the_answer(self):
        f = follower()
        self.assertEqual(f.step(QUIET, 0).hold, {"e"})
        for t in (.5, 1.0, 1.5):
            self.assertFalse(f.step(QUIET, t).hold)          # стоим и ждём
            self.assertEqual((f.history.pending, f.history.confirmed), ({1}, set()))
        f.step(TOLD, 1.6)
        self.assertEqual((f.history.pending, f.history.confirmed), (set(), {1}))
        self.assertIn("w", f.step(TOLD, 1.7).hold)

    def test_ignored_press_is_repeated_and_then_reported(self):
        f, presses, held = follower(), 0, False
        for i in range(1000):
            hold = f.step(QUIET, i * .05).hold
            presses, held = presses + ("e" in hold and not held), "e" in hold
            if f.failure:
                break
        self.assertEqual(presses, TRIES)
        self.assertFalse(hold)
        self.assertIn("1", f.failure)
        self.assertEqual((f.history.pending, f.history.confirmed), ({1}, set()))

    def beside(self, offset, known=True, seconds=40):
        """Бот стоит у кнопки, но смотрит на offset градусов мимо и сам этого не знает. Подсказка видна отовсюду."""
        f = follower()
        turned, presses, held, screen = 0.0, [], False, QUIET
        def locate(gray, place, behind, ahead):
            away = (offset - turned + 180) % 360 - 180           # где кнопка: градусы вправо от взгляда
            return Fix(1, 50, away, 1.0) if known and abs(away) < 25 else None
        f.route.locate = locate
        for i in range(int(seconds / .05)):
            command = f.step(screen, i * .05)
            turned += command.turn
            if "e" in command.hold and not held:
                presses.append(round((offset - turned + 180) % 360 - 180))
            held = "e" in command.hold
            screen = TOLD if held and abs(presses[-1]) < 20 else QUIET
            if f.failure or f.history.confirmed:
                break
        return f, presses

    def test_unanswered_press_beside_the_button_turns_to_it(self):
        """Живая попытка 30.12.2026 065609: трижды нажал E, глядя в дверной проём рядом с рубильником."""
        for offset in (-150, -70, 45, 70, 180):
            with self.subTest(offset=offset):
                f, presses = self.beside(offset)
                self.assertEqual((f.failure, f.history.confirmed, len(presses)), (None, {1}, 2))
                self.assertLess(abs(presses[-1]), 5)

    def test_button_never_recognized_is_pressed_as_before(self):
        f, presses = self.beside(90, known=False)
        self.assertEqual(presses, [90] * TRIES)                  # после полного круга смотрим туда же
        self.assertIn("1", f.failure)

    def test_button_too_far_to_recognize_is_approached_by_the_nodes_before_it(self):
        """Живая попытка 02.01.2027 030840: стоял в шаге от рубильника, его кадр не узнал и пятился."""
        f = follower(prompted=False)
        nodes = [Node(frozenset({"w"}), 0, "e" if i == 5 else None, features=i) for i in range(12)]
        f.route.nodes, f.place, f.tap_from, f.gray = nodes, 5.0, 1, QUIET
        f.route.matcher.compare = lambda _, features: (40, 0.0, 0.6) if features == 4 else None
        holds = [f._reach(QUIET, i * .05, .05, 5).hold for i in range(60)]
        self.assertTrue(all(hold == {"w"} for hold in holds))
        f.route.matcher.prompted = lambda *_: True
        self.assertEqual(f._reach(QUIET, 3.1, .05, 5).hold, {"e"})

    def test_press_waits_for_the_prompt_when_the_count_reaches_the_button(self):
        f = follower(prompted=False)
        f.route.nodes = [Node(frozenset({"w"}), 0, "e" if i == 5 else None) for i in range(12)]
        f.route.locate, f.place, f.best, f.tap_from = (lambda *_: Fix(3, 50, 0.0, 1.0)), 3.9, 3.9, 1
        for i in range(10):                      # редкий кадр: за такт счёт перескакивает узел перед кнопкой
            self.assertNotIn("e", f.step(QUIET, i * .3).hold)

    def test_no_turn_when_already_facing_the_button(self):
        f, presses = follower(), []
        for i in range(90):
            command = f.step(QUIET, i * .05)
            self.assertEqual(command.turn, 0)
            presses += [i] if "e" in command.hold and (not presses or i - presses[-1] > 20) else []
        self.assertEqual(len(presses), 2)
        self.assertLess((presses[1] - presses[0]) * .05, .4 + CONFIRM + .2)      # осмотр не задерживает повтор

    def test_second_press_can_succeed(self):
        f = follower()
        f.step(QUIET, 0)
        f.step(QUIET, .5)
        self.assertIn("e", f.step(QUIET, .4 + CONFIRM + .1).hold)
        f.step(TOLD, 4)
        self.assertEqual(f.history.confirmed, {1})
        self.assertIsNone(f.failure)

    def test_late_answer_to_the_first_press_counts(self):
        """Живая попытка 27.12.2026: рубильник сработал, а надпись появилась во время второго нажатия."""
        again = .4 + CONFIRM + .1
        for frames in ([(again + .1, TOLD)],                          # пока держим E снова
                       [(again + .1, TOLD), (again + 1, MOVED)],
                       [(again + 1, MOVED)]):                         # середину пропустили, видим только в углу
            f = follower()
            f.step(QUIET, 0)
            f.step(QUIET, .5)
            self.assertIn("e", f.step(QUIET, again).hold)
            for t, frame in frames:
                f.step(frame, t)
            self.assertEqual(f.history.confirmed, {1})
            self.assertEqual(f.next_tap(), 12)

    def test_answer_between_presses_counts(self):
        f = follower()
        f.route.matcher.prompted = lambda *_: f.at < 1           # после нажатия подсказки больше нет: ищем кнопку
        f.step(QUIET, 0)
        f.step(QUIET, .5)
        f.step(QUIET, .4 + CONFIRM + .1)
        self.assertNotIn("e", f.step(TOLD, .4 + CONFIRM + .2).hold)
        self.assertEqual(f.history.confirmed, {1})

    def test_old_banner_moving_to_the_corner_does_not_count(self):
        f = follower()
        f.step(TOLD, 0)
        for t, frame in ((.5, TOLD), (.7, QUIET), (.9, MOVED), (1.5, MOVED)):
            f.step(frame, t)
        self.assertFalse(f.history.confirmed)

    def test_old_banner_does_not_count(self):
        f = follower()
        f.step(TOLD, 0)
        f.step(TOLD, .5)
        f.step(QUIET, 1)
        self.assertFalse(f.history.confirmed)
        f.step(TOLD, 1.5)
        self.assertEqual(f.history.confirmed, {1})

    def test_blind_press_needs_the_answer_too(self):
        f = follower(prompted=False)
        self.assertNotIn("e", f.step(QUIET, 0).hold)
        self.assertIn("e", f.step(QUIET, TAP_WAIT + .1).hold)
        f.step(QUIET, TAP_WAIT + 1)
        self.assertEqual(f.history.pending, {1})
        self.assertFalse(f.history.held | f.history.confirmed)

    def test_escape_keeps_watching_for_the_answer(self):
        for t in (.2, .8):                       # прервано удержание; прервано ожидание
            for frame, confirmed in ((TOLD, {1}), (QUIET, set())):
                f = follower()
                f.step(QUIET, 0)
                if t > .4:
                    f.step(QUIET, .5)
                self.assertTrue(f.flee(t))
                self.assertNotIn("e", f.step(frame, t + .1).hold)
                self.assertEqual(f.history.confirmed, confirmed)
                self.assertEqual(f.next_tap(), 12 if confirmed else 1)

    def test_escape_is_never_cut_short_by_a_failure(self):
        f = follower()
        f.history.tries[1] = TRIES - 1
        f.step(QUIET, 0)
        f.step(QUIET, .5)
        f.flee(1)
        self.assertTrue(f.step(QUIET, .4 + CONFIRM + .2).hold or f.fleeing)
        self.assertIsNone(f.failure)

    def test_interrupted_holds_are_not_counted(self):
        f = follower()
        f.gray = QUIET
        for i in range(TRIES + 1):
            f._press(1, i * 10)
            f.flee(i * 10 + .1)
        self.assertFalse(f.history.tries)
        self.assertIsNone(f.failure)

    def test_pause_keeps_the_unanswered_key(self):
        f = follower()
        f.step(QUIET, 0)
        f.step(QUIET, .5)
        self.assertEqual(follower(history=f.history).next_tap(), 1)


class BannerTest(unittest.TestCase):
    def setUp(self):
        self.eyes = ReflexObserver(load("fnaf"))

    def frame(self, level, text=True):
        image = np.full((360, 576), level, np.uint8)
        image[62:106, 300:330] = min(255, level + 60)        # за надписью бывает светлый предмет
        if text:
            h, w = self.eyes.done_template.shape
            image[78:78 + h, 227:227 + w] = cv2.add(image[78:78 + h, 227:227 + w], self.eyes.done_template)
        return image

    def test_banner_on_different_backgrounds(self):
        for level in (0, 40, 100):
            self.assertTrue(self.eyes.done(self.frame(level)), level)
            self.assertFalse(self.eyes.done(self.frame(level, text=False)), level)

    def test_banner_that_moved_to_the_corner(self):
        h, w = self.eyes.done_template.shape
        image = self.frame(20, text=False)
        image[21:21 + h, 44:44 + w] = cv2.add(image[21:21 + h, 44:44 + w], self.eyes.done_template)     # место с живой записи
        self.assertEqual(self.eyes.done(image), 2)
        self.assertEqual(self.eyes.done(self.frame(20)), 1)

    def test_other_text_is_not_the_banner(self):
        image = cv2.putText(self.frame(20, text=False), "Chica is here", (225, 90), cv2.FONT_HERSHEY_SIMPLEX, .5, 255, 1)
        self.assertFalse(self.eyes.done(image))


class SessionTest(unittest.TestCase):
    def test_confirmed_press_is_logged_once(self):
        def confirmed(follower, gray, now, delay=.12):
            follower.history.confirmed.add(1)
            return SimpleNamespace(hold=frozenset(), tap=None, turn=0)
        with unittest.mock.patch.object(Follower, "step", confirmed):
            trace = encounters.replay([encounters.Frame(0), encounters.Frame(50), encounters.Frame(100)])
        self.assertEqual(sum(list(step.events).count("interaction_confirmed") for step in trace), 1)

    def test_failure_ends_the_run_with_keys_released(self):
        def broken(follower, gray, now, delay=.12):
            follower.failure = "нажатие в узле 1 не сработало"
            return SimpleNamespace(hold=frozenset({"w"}), tap=None, turn=0)
        with unittest.mock.patch.object(Follower, "step", broken):
            trace = encounters.replay([encounters.Frame(0), encounters.Frame(50)])
        self.assertEqual(len(trace), 1)
        self.assertEqual((trace[0].mode, trace[0].keys), ("stop", ""))
        self.assertIn("interaction_failed", trace[0].events)


if __name__ == "__main__":
    unittest.main()
