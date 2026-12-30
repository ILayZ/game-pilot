"""GP-37 offline comparison. Pass whole GP-32 runs in chronological order
(oldest first, never sort by relative t). Only delivered alarms count.
One prediction per observed second. Overlapping windows are correlated.
Kaplan-Meier assumes independent censoring within each group. Long attempts
contribute more seconds. Estimates apply only to confirmed positions.
No control actions. GP-38 may inspect groups with status ok only.
"""
from collections import defaultdict
from itertools import groupby

from risk_map import analyze


def samples(rows, horizon):
    """Complete labels for diagnostics only. Never fit on this subset."""
    for key, duration, event in _followup(rows, horizon):
        if key[1] is not None and (event or duration >= horizon):
            yield key, int(event)


def _followup(rows, horizon):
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
            known = row.get("confirmed") is True and type(section) is int and section >= 0
            key = (row["version"], section if known else None, row["manual"], row["mode"], window)
            yield key, min(end - t, horizon), caught and end <= t + horizon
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


def _risk(items, horizon, minimum):
    # Captures resolve the outcome early. For a thin horizon risk set,
    # require a strict majority of runs with known outcomes and either
    # follow-up to the horizon or KM survival reaching zero.
    reached = {i for i, d, _ in items if d >= horizon}
    known = reached | {i for i, _, event in items if event}
    support = len(known)
    if support < minimum:
        return support, None
    if len(reached) < minimum and 2 * support <= len({i for i, _, _ in items}):
        return support, None
    remaining = len(items)
    survival = 1.0
    by_time = lambda item: item[1]
    for _, tied in groupby(sorted(items, key=by_time), key=by_time):
        batch = list(tied)
        # Captures precede censoring at the same instant.
        survival *= 1 - sum(event for _, _, event in batch) / remaining
        remaining -= len(batch)
    if not reached and survival > 0:
        return support, None
    return support, 1 - survival


def _compare(runs, split, horizon, minimum):
    train, test = defaultdict(list), defaultdict(list)
    excluded = defaultdict(lambda: [0, set()])
    for i, rows in enumerate(runs):
        target = train if i < split else test
        for key, duration, event in _followup(rows, horizon):
            if key[1] is None:
                version, _, manual, mode, window = key
                cell = (i < split, version, manual, mode, window)
                excluded[cell][0] += 1
                if event:
                    excluded[cell][1].add(i)
                continue
            target[key].append((i, duration, event))

    estimates = {k: _risk(v, horizon, minimum) for k, v in train.items()}
    groups = []
    count = 0
    error = baseline_error = 0.0
    for key in sorted(train.keys() | test.keys()):
        version, section, manual, mode, window = key
        items = test[key]
        n, probability = estimates.get(key, (0, None))
        nb, baseline = estimates.get(key[:-1] + ("background",), (0, None))
        nt, observed = _risk(items, horizon, minimum)
        supported = None not in (probability, baseline, observed)
        groups.append(dict(version=version, section=section, manual=manual, mode=mode,
                           window=window, train_attempts=n, background_attempts=nb,
                           weighting="per second, attempts with known outcomes",
                           test_attempts=nt, seconds=len(items), observed=observed,
                           train_seconds=len(train[key]),
                           train_censored=sum(d < horizon and not e for _, d, e in train[key]),
                           test_censored=sum(d < horizon and not e for _, d, e in items),
                           probability=probability if supported else None,
                           baseline=baseline if supported else None,
                           status="ok" if supported else "insufficient_data"))
        if supported and window != "background":
            # Constant forecast within a cell: integrate binary loss against
            # held-out KM risk, using identical weights for both predictors.
            count += len(items)
            for_baseline = observed * (1 - baseline)**2 + (1 - observed) * baseline**2
            baseline_error += len(items) * for_baseline
            error += len(items) * (observed * (1 - probability)**2 + (1 - observed) * probability**2)
    # Unknown positions cannot be attributed to a particular section.
    skipped = [dict(split="train" if training else "test", version=v, manual=m,
                    mode=mode, window=w, seconds=seconds, captures=len(events))
               for (training, v, m, mode, w), (seconds, events) in sorted(excluded.items())]
    return dict(status="ok" if count else "insufficient_data", n=count,
                brier=error / count if count else None,
                baseline_brier=baseline_error / count if count else None,
                groups=groups, excluded_unknown=skipped)
