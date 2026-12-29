"""GP-37 offline comparison. Pass whole GP-32 runs in chronological order
(oldest first, never sort by relative t). Only delivered alarms count.
One prediction per observed second. Overlapping windows are correlated.
Early non-capture endings are censored, which may bias observed rates.
No control actions. GP-38 may inspect groups with status ok only.
"""
from collections import defaultdict
from statistics import mean

from risk_map import analyze


def samples(rows, horizon):
    """Yield (context, label). Future observations determine only the label."""
    end = rows[-1]["t"]
    caught = rows[-1].get("outcome") == "caught"
    alarm = None
    t = rows[0]["t"]
    for row, following in zip(rows, rows[1:]):
        if row.get("alarm") is True:
            alarm = row["t"]
        section = row.get("section")
        while t < following["t"]:
            age = float("inf") if alarm is None else t - alarm
            window = "0-20" if age < 20 else "20-35" if age < 35 else "background"
            if (row.get("confirmed") is True and type(section) is int and section >= 0
                    and (caught or t + horizon <= end)):
                yield (row["version"], section, row["manual"], row["mode"], window), int(
                    caught and end <= t + horizon)
            t += 1


def evaluate(runs, split, minimum=5):
    """Freeze frequencies on runs[:split]. Never update them on held-out runs.
    minimum counts distinct attempts per cell. Background = no alarm in 35s.
    Groups report calibration on held-out seconds, with a matched baseline.
    """
    if not 0 < split < len(runs) or minimum < 1:
        raise ValueError("invalid cutoff or minimum")
    seen = set()
    for rows in runs:
        keys = {(r["version"], r["attempt"]) for r in rows}
        if len(keys) != 1 or keys & seen:
            raise ValueError("missing, mixed or repeated attempt")
        seen.update(keys)
        analyze(rows)
    return {h: _compare(runs, split, h, minimum) for h in (5, 10, 20)}


def _compare(runs, split, horizon, minimum):
    train = defaultdict(list)
    test = defaultdict(list)
    for i, rows in enumerate(runs):
        target = train if i < split else test
        for key, label in samples(rows, horizon):
            target[key].append((i, label))

    def stats(items):
        return len({i for i, _ in items}), mean(y for _, y in items) if items else None

    groups = []
    errors, baseline_errors = [], []
    for key, items in sorted(test.items()):
        version, section, manual, mode, window = key
        n, probability = stats(train[key])
        nb, baseline = stats(train[key[:-1] + ("background",)])
        nt, observed = stats(items)
        supported = min(n, nb, nt) >= minimum
        groups.append(dict(version=version, section=section, manual=manual, mode=mode,
                           window=window, train_attempts=n, background_attempts=nb,
                           test_attempts=nt, seconds=len(items), observed=observed,
                           probability=probability if supported else None,
                           baseline=baseline if supported else None,
                           status="ok" if supported else "insufficient_data"))
        if supported and window != "background":
            errors.extend((probability - y) ** 2 for _, y in items)
            baseline_errors.extend((baseline - y) ** 2 for _, y in items)
    return dict(status="ok" if errors else "insufficient_data", n=len(errors),
                brier=mean(errors) if errors else None,
                baseline_brier=mean(baseline_errors) if errors else None,
                groups=groups)
