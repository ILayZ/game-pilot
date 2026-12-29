import unittest

from detect_check import iou, score, worse

FAR, CLOSE = (.4, .4, .6, .8), (.1, 0, .9, 1)


class Score(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(iou(FAR, FAR), 1)
        self.assertEqual(iou((0, 0, .1, .1), FAR), 0)

    def test_far_and_close_are_counted_apart(self):
        r = score([([("chica", FAR)], [("chica", FAR)]), ([("chica", CLOSE)], [])], .75)
        self.assertEqual(r, {"chica far": dict(seen=1, all=1), "chica close": dict(seen=0, all=1), "false": 0})

    def test_wrong_name_or_place_is_a_miss_and_a_false_box(self):
        for found in ([("monty", FAR)], [("chica", (0, 0, .1, .1))]):
            r = score([([("chica", FAR)], found)], .75)
            self.assertEqual((r["chica far"]["seen"], r["false"]), (0, 1))

    def test_one_box_does_not_cover_two_enemies(self):
        r = score([([("chica", FAR), ("chica", FAR)], [("chica", FAR)])], .75)
        self.assertEqual(r["chica far"], dict(seen=1, all=2))


class Worse(unittest.TestCase):
    base = {"chica far": dict(seen=5, all=9), "false": 3}

    def test_same_and_one_frame_pass(self):
        self.assertEqual(worse(self.base, self.base), [])
        self.assertEqual(worse({"chica far": dict(seen=4, all=9), "false": 4}, self.base), [])

    def test_regressions_are_reported(self):
        self.assertEqual(len(worse({"chica far": dict(seen=3, all=9), "false": 5}, self.base)), 2)

    def test_other_set_or_no_baseline_fails(self):
        self.assertTrue(worse(self.base, {}))
        self.assertTrue(worse({"chica far": dict(seen=5, all=8), "false": 3}, self.base))


if __name__ == "__main__":
    unittest.main()
