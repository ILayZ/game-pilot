from dataclasses import replace
"""python -m unittest discover -s tests -t .   (из папки fnaf-vlm)"""
import unittest

from bot.policy import Action, Do, Turn, decide
from bot.state import BotState, Reflex, Scene, Side, Threat, View

FAR_LEFT = Threat(Side.LEFT, near=False)
NEAR_CENTER = Threat(Side.CENTER, near=True)


def play(at, threat=None, open_side=Side.CENTER):
    return View(at, Scene.PLAY, threat, open_side)


def hiding(at, threat=None):
    return View(at, Scene.HIDING, threat)


def after(*events):
    state = BotState()
    for e in events:
        state = state.see(e) if isinstance(e, View) else state.sense(e)
    return state


class Blind(unittest.TestCase):
    def test_waits_before_first_answer(self):
        self.assertEqual(decide(BotState(), 0).do, Do.WAIT)

    def test_waits_when_answers_stop(self):
        state = after(play(0))
        self.assertEqual(decide(state, 9).do, Do.EXPLORE)
        self.assertEqual(decide(state, 11).do, Do.WAIT)

    def test_late_answer_does_not_overwrite_newer_one(self):
        state = after(play(4), play(0, NEAR_CENTER))
        self.assertEqual(decide(state, 5).do, Do.EXPLORE)


class Threats(unittest.TestCase):
    def test_single_far_sighting_backs_off_away_from_it(self):
        self.assertEqual(decide(after(play(0, FAR_LEFT)), 1), Action(Do.BACK_OFF, Turn.RIGHT, 0))

    def test_second_sighting_means_flee(self):
        self.assertEqual(decide(after(play(0, FAR_LEFT), play(4, FAR_LEFT)), 5).do, Do.FLEE)

    def test_near_threat_means_flee_at_once(self):
        self.assertEqual(decide(after(play(0, NEAR_CENTER)), 1), Action(Do.FLEE, Turn.AROUND, 0))

    def test_one_clear_frame_does_not_cancel_flight_or_repeat_turn(self):
        state = after(play(0, NEAR_CENTER), play(4))
        self.assertEqual(decide(state, 5), Action(Do.FLEE, Turn.AROUND, 0))

    def test_false_alarm_is_forgotten(self):
        state = after(play(0, FAR_LEFT), play(4), play(8))
        self.assertEqual(decide(state, 9).do, Do.EXPLORE)

    def test_old_sighting_does_not_confirm_new_one(self):
        state = after(play(0, FAR_LEFT), play(20, FAR_LEFT))
        self.assertEqual(decide(state, 21).do, Do.BACK_OFF)

    def test_hides_only_with_threat_and_fresh_prompt(self):
        prompt = Reflex(1, hide_prompt=True)
        self.assertEqual(decide(after(play(0, NEAR_CENTER), prompt), 1.1).do, Do.HIDE)
        self.assertEqual(decide(after(play(0, NEAR_CENTER), prompt), 3).do, Do.FLEE)
        self.assertEqual(decide(after(play(0), prompt), 1.1).do, Do.EXPLORE)


class Use(unittest.TestCase):
    def test_presses_a_button_once_and_not_next_to_an_enemy(self):
        button = Reflex(10, use_since=9.5)
        state = after(play(9), button)
        self.assertEqual(decide(state, 10), Action(Do.USE, basis=10))
        self.assertEqual(decide(replace(state, used_at=5), 10).do, Do.EXPLORE)
        self.assertEqual(decide(after(play(9, NEAR_CENTER), button), 10).do, Do.FLEE)
        self.assertEqual(decide(after(play(9, FAR_LEFT), button), 10).do, Do.USE)


class NotTheGame(unittest.TestCase):
    def test_waits_for_loading_then_looks_around(self):
        other = [View(t, Scene.OTHER) for t in (0, 4, 8)]
        self.assertEqual(decide(after(*other[:2]), 5).do, Do.WAIT)
        self.assertEqual(decide(after(*other), 9).do, Do.SCAN)


PROMPT = Reflex(-5, hide_prompt=True)     # перед укрытием OpenCV видел подсказку


class Hiding(unittest.TestCase):
    def test_stays_then_leaves(self):
        state = after(PROMPT, play(0, NEAR_CENTER), hiding(4), hiding(8), hiding(12), hiding(16), hiding(20))
        self.assertEqual(decide(state, 19.9).do, Do.WAIT)
        self.assertEqual(decide(state, 20.1), Action(Do.LEAVE_HIDING, basis=20))

    def test_one_answer_is_not_enough(self):
        """Вживую Gemini принял за укрытие тёмную стену с фонариком."""
        state = after(PROMPT, play(0), hiding(4))
        self.assertFalse(state.hidden)
        self.assertEqual(decide(state, 5).do, Do.WAIT)

    def test_exit_prompt_decides_whatever_gemini_says(self):
        inside = [Reflex(t, exit_prompt=True) for t in range(1, 17)]
        state = after(play(0), *inside[:8], play(8.1), *inside[8:12], play(12.1), *inside[12:], play(16.1))
        self.assertEqual(state.hidden_since, 1)
        self.assertEqual(decide(state, 16.2).do, Do.LEAVE_HIDING)
        self.assertTrue(state.sense(Reflex(16.5)).hidden)
        self.assertFalse(state.sense(Reflex(17.5)).hidden)

    def test_no_hiding_without_a_prompt_seen_before(self):
        state = after(play(0), hiding(4), hiding(8), hiding(12))
        self.assertFalse(state.hidden)
        self.assertEqual(state.view.scene, Scene.PLAY)

    def test_threat_outside_restarts_the_wait(self):
        state = after(PROMPT, hiding(0), hiding(4), hiding(8, FAR_LEFT), hiding(12), hiding(16))
        self.assertEqual(decide(state, 17).do, Do.WAIT)
        self.assertEqual(decide(state, 20).do, Do.LEAVE_HIDING)

    def test_one_wrong_clear_does_not_lose_hiding(self):
        """Так ошиблась модель на hiding_01: HIDING, CLEAR, HIDING."""
        state = after(PROMPT, hiding(-4), hiding(0), play(4))
        self.assertTrue(state.hidden)
        self.assertEqual(decide(state, 5).do, Do.WAIT)
        self.assertEqual(after(PROMPT, hiding(-4), hiding(0), play(4), hiding(8)).hidden_since, 0)

    def test_two_play_frames_mean_we_are_out(self):
        self.assertFalse(after(PROMPT, hiding(-4), hiding(0), play(4), play(8)).hidden)

    def test_does_not_leave_blind(self):
        self.assertEqual(decide(after(PROMPT, hiding(0), hiding(4)), 30).do, Do.WAIT)


class Watch(unittest.TestCase):
    CALM = (play(0), play(4), play(8))

    def test_opens_watch_only_when_calm_and_goal_unknown(self):
        self.assertEqual(decide(after(*self.CALM), 9), Action(Do.OPEN_WATCH, basis=8))
        self.assertEqual(decide(after(*self.CALM[:2]), 5).do, Do.EXPLORE)
        known = View(0, Scene.PLAY, objective="Починить голову робота")
        self.assertEqual(decide(after(known, *self.CALM[1:]), 9).do, Do.EXPLORE)

    def test_does_not_reopen_watch_at_once(self):
        state = after(*self.CALM, View(12, Scene.WATCH), play(16), play(20), play(24))
        self.assertEqual(decide(state, 25).do, Do.EXPLORE)

    def test_goal_survives_gameover(self):
        state = after(View(0, Scene.WATCH, objective="Цель"), View(4, Scene.GAMEOVER), play(8))
        self.assertEqual(state.objective, "Цель")


class MenusAndMovement(unittest.TestCase):
    def test_closes_watch_and_keeps_threat(self):
        state = after(play(0, NEAR_CENTER), View(4, Scene.WATCH))
        self.assertEqual(decide(state, 5).do, Do.CLOSE_WATCH)
        self.assertTrue(state.threat_active(5))

    def test_waits_on_pause_or_static_and_keeps_threat(self):
        state = after(play(0, NEAR_CENTER), View(4, Scene.OTHER))
        self.assertEqual(decide(state, 5).do, Do.WAIT)
        self.assertEqual(decide(state.see(play(6)), 7).do, Do.FLEE)

    def test_gameover_retries_and_forgets_everything(self):
        state = after(hiding(0, NEAR_CENTER), View(4, Scene.GAMEOVER))
        self.assertEqual(decide(state, 5), Action(Do.RETRY, basis=4))
        self.assertFalse(state.hidden or state.threat_active(5))

    def test_stops_as_soon_as_the_screen_is_not_the_game(self):
        state = after(play(0, NEAR_CENTER), Reflex(1, playing=False))
        self.assertEqual(decide(state, 1).do, Do.WAIT)

    def test_explores_toward_open_side(self):
        self.assertEqual(decide(after(play(0, open_side=Side.LEFT)), 1).turn, Turn.LEFT)
        self.assertEqual(decide(after(play(0, open_side=None)), 1).do, Do.SCAN)

    def test_turns_when_stuck_even_while_fleeing(self):
        stuck = Reflex(2, stuck_since=2)
        self.assertEqual(decide(after(play(0), stuck), 2), Action(Do.SCAN, basis=2))
        self.assertEqual(decide(after(play(0, NEAR_CENTER), stuck), 2), Action(Do.FLEE, Turn.RIGHT, 2))


if __name__ == "__main__":
    unittest.main()
