import unittest
from risk_map import analyze


class Risk(unittest.TestCase):
    def test_return(self):
        rows = [dict(t=t, section=s, alarm=t==0, mode="escape" if t==20 else "normal",
                     outcome="caught" if t==40 else "") for t,s in
                [(0,1),(10,2),(20,1),(25,None),(36,1),(40,1)]]
        for r in rows:
            r.update(attempt="a", version="v", manual=True, confirmed=r["section"] is not None)
        rows[3]["section"] = 827
        data = analyze(rows)
        self.assertEqual(sum(r["seconds"] for r in data), 40)
        self.assertEqual(sum(r["caught"] for r in data), 1)
        self.assertEqual(sum(r["advanced"] for r in data), 1)
        self.assertEqual(sum(r["seconds"] for r in data if r["window"]=="20-35"), 15)
        self.assertEqual(sum(r["seconds"] for r in data if r["section"]=="unknown"), 11)
        self.assertEqual(sum(r["entries"] for r in data if r["section"]=="1"), 3)
        self.assertTrue(all(r["small"] for r in data))

    def test_censor(self):
        rows = [dict(attempt=i, version="v", t=t, manual=False, mode="hide",
                     section=1, confirmed=True) for i in range(2) for t in (0,3)]
        r, = analyze(rows)
        self.assertEqual((r["attempts"],r["seconds"],r["censored"]), (2,6,2))
        with self.assertRaises(ValueError):
            analyze(rows + rows)

    def test_alarm_reset_and_denominator(self):
        rows = [dict(version="v", attempt=i, manual=False, mode="normal",
                     section=0, confirmed=True, alarm=t in (0,10), t=t,
                     outcome="caught" if t==50 else "")
                for i in range(5) for t in (0,10,50)]
        bins = {b["window"]: b for b in analyze(rows)}
        self.assertEqual(bins["0-20"]["seconds"], 150)
        self.assertEqual(bins["20-35"]["seconds"], 75)
        self.assertEqual(bins["background"]["caught_per_min"], 12)
