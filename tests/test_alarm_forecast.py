import unittest

from alarm_forecast import samples, evaluate


def run(i, alarm=False, caught=False, end=6):
    row = dict(version="v", attempt=i, manual=False, mode="normal",
               section=1, confirmed=True)
    return [dict(row, t=0, alarm=alarm),
            dict(row, t=end, outcome="caught" if caught else "time_limit")]


class ForecastTest(unittest.TestCase):
    def test_reset_and_future(self):
        rows = run(1, True, end=40)
        rows.insert(1, dict(rows[0], t=19))
        first = list(samples(rows, 5))
        self.assertEqual(first[20][0][-1], "0-20")
        self.assertEqual(first[18][0], list(samples(run(1, True, end=40), 5))[18][0])
        self.assertEqual(list(samples(run(1, True, end=40), 5))[20][0][-1], "20-35")

    def test_censor_and_unknown(self):
        self.assertEqual(list(samples(run(1, end=4), 5)), [])
        self.assertEqual(list(samples(run(1, caught=True, end=4), 5))[0][1], 1)
        rows = run(1)
        rows[0]["confirmed"] = False
        self.assertFalse(list(samples(rows, 5)))

    def test_split(self):
        with self.assertRaises(ValueError):
            evaluate([run(1), run(1)], 1)
        with self.assertRaises(ValueError):
            evaluate([run(1), run(2)], 0)

    def test_no_signal_and_sparse(self):
        report = evaluate([run(i) for i in range(10)], 5)
        self.assertIsNone(report[5]["brier"])
        self.assertEqual(report[5]["status"], "insufficient_data")

    def test_paired_baseline(self):
        runs = [run(i, bool(i % 2), bool(i % 2), 5) for i in range(24)]
        result = evaluate(runs, 12)[5]
        self.assertEqual(result["brier"], 0)
        # Six alarm attempts, five seconds each. Both scores use only these seconds.
        self.assertEqual(result["baseline_brier"], 1)
        self.assertEqual(result["n"], 30)

    def test_equal_rates(self):
        runs = [run(i, bool(i % 2), end=25) for i in range(24)]
        for result in evaluate(runs, 12).values():
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["baseline_brier"], result["brier"])

    def test_short_followup_cannot_establish_twenty_second_risk(self):
        runs = [run(i, bool(i % 2), i % 20 < 2, 15) for i in range(200)]
        result = evaluate(runs, 100)[20]
        self.assertEqual(result["status"], "insufficient_data")
        self.assertTrue(all(g["probability"] is None for g in result["groups"]))

    def test_independent_censoring(self):
        import random
        rng = random.Random(37)
        runs = []
        for i in range(3000):
            limit = rng.uniform(5, 25) if i % 2 else 60
            event = rng.expovariate(1 / 120)
            runs.append(run(i, bool(i % 2), event <= limit, min(event, limit)))
        result = evaluate(runs, 1500)[20]
        group = next(g for g in result["groups"] if g["window"] == "0-20")
        self.assertEqual(group["status"], "ok")
        for field in ("probability", "observed", "baseline"):
            self.assertAlmostEqual(group[field], .154, delta=.06)
        self.assertAlmostEqual(result["brier"], .13, delta=.05)

    def test_training_only_and_unknown_position(self):
        runs = [run(i, i < 5, end=25) for i in range(15)]
        lost = run(15, True, True, 10)
        lost[0]["confirmed"] = False
        report = evaluate(runs + [lost], 10)[5]
        group = next(g for g in report["groups"] if g["window"] == "0-20")
        self.assertEqual(group["status"], "insufficient_data")
        self.assertEqual(group["test_attempts"], 0)
        self.assertEqual(report["excluded_unknown"][0]["seconds"], 10)
        self.assertEqual(report["excluded_unknown"][0]["captures"], 1)

    def test_all_captured_before_horizon(self):
        runs = [run(i, bool(i % 2), True, 12) for i in range(24)]
        result = evaluate(runs, 12)[20]
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["brier"], 0)

    def test_rare_censoring_and_few_survivors(self):
        runs = [run(i, bool(i % 2), i % 40 >= 4,
                    20 if i % 40 < 2 else 12) for i in range(80)]
        group = next(g for g in evaluate(runs, 40)[20]["groups"]
                     if g["window"] == "0-20")
        self.assertEqual(group["status"], "ok")
        self.assertGreater(group["probability"], .85)
        self.assertLess(group["probability"], 1)
