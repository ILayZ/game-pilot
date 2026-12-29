import unittest

from replay_check import MISSES, track, worse


def rows(places, points=20):
    return [dict(frame=i, place=p, points=points) for i, p in enumerate(places)]


class Track(unittest.TestCase):
    def test_follows_its_own_answers_not_the_journal(self):
        asked = []
        track(rows([10, 12, 14]), lambda frame, place: asked.append(place) or [11, 13, 15][frame])
        self.assertEqual(asked, [10, 11, 13])

    def test_far_answer_is_wrong_and_no_answer_is_missed(self):
        r = track(rows([10, 11, 12]), lambda frame, place: [10, 40, None][frame])
        self.assertEqual((r["right"], r["wrong"], r["missed"]), (1, 1, 1))

    def test_loss_is_counted_and_restarts_from_the_journal(self):
        asked = []
        r = track(rows([*range(10, 10 + MISSES), 50]), lambda frame, place: asked.append(place))
        self.assertEqual((r["lost"], asked[-1]), (1, 50))

    def test_standing_still_counts_once(self):
        self.assertEqual(track(rows([10, 10, 10.2, 11]), lambda *a: 10)["frames"], 2)

    def test_frames_the_bot_did_not_recognise_live_are_not_counted(self):
        self.assertEqual(track(rows([10, 10], points=None), lambda *a: 10)["frames"], 0)


class Worse(unittest.TestCase):
    base = dict(a=dict(frames=100, right=90, wrong=2, missed=8, lost=0))

    def test_same_and_small_noise_pass(self):
        self.assertEqual(worse(self.base, self.base), [])
        self.assertEqual(worse(dict(a=dict(self.base["a"], right=88, missed=10)), self.base), [])

    def test_each_kind_of_regression_is_reported(self):
        for change in (dict(right=87), dict(wrong=5), dict(lost=2), dict(frames=99)):
            self.assertEqual(len(worse(dict(a=dict(self.base["a"], **change)), self.base)), 1, change)

    def test_missing_recording_or_baseline_fails(self):
        self.assertTrue(worse({}, self.base))
        self.assertTrue(worse(self.base, {}))


if __name__ == "__main__":
    unittest.main()
