"""Offline normalized JSONL -> CSV stdout, summary stderr. No game imports.

Each row starts a half-open observation until the next timestamp in the
same (version, attempt). Emit an unconfirmed row at loss of tracking.
Required: version (safe tag), attempt, manual (start flag), t (seconds),
mode (normal/escape/hide). Optional: confirmed + integer section, alarm
(delivered pulse), outcome (terminal GP-30 code, last row only).
Include only valid attempts or explicitly right-censored observations.
caught_last_known: captures by the last confirmed section, since the place is
usually already unknown at the capture. A count, not a rate.
From series.py folders: python risk_map.py VERSION NODE,NODE,... runs/SERIES ...
"""
import csv
import json
import math
import re
import sys
from collections import defaultdict


def analyze(rows):
    runs = defaultdict(list)
    for r in rows:
        key = r["version"], r["attempt"]
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", key[0]):
            raise ValueError("invalid version")
        run = runs[key]
        if (type(r["t"]) not in (int, float) or not math.isfinite(r["t"])
                or r["t"] < 0 or r["mode"] not in ("normal", "escape", "hide")
                or type(r["manual"]) is not bool
                or run and (run[-1]["t"] >= r["t"] or run[-1].get("outcome")
                            or r["manual"] != run[0]["manual"])):
            raise ValueError("invalid observation sequence")
        run.append(r)

    buckets = {}

    def bucket(key):
        version, section, manual, mode, window = key
        return buckets.setdefault(key, dict(
            version=version, section=section, manual=manual, mode=mode, window=window,
            attempts=set(), entries=0, seconds=0., caught=0, caught_last_known=0, lost=0, advanced=0, censored=0))

    for (version, attempt), run in runs.items():
        alarm = None
        previous = None
        known = None
        for i, row in enumerate(run):
            t = row["t"]
            section = row.get("section")
            if row.get("confirmed") is not True or type(section) is not int or section < 0:
                section = None
            if section is not None:
                known = section
            if row.get("alarm") is True:
                alarm = t
            last = i == len(run)-1
            stop = t if last else run[i+1]["t"]
            cuts = [t]
            if alarm is not None:
                cuts.extend(x for x in (alarm+20, alarm+35) if t < x < stop)
            cuts.append(stop)
            for left, right in zip(cuts, cuts[1:]):
                window = ("background" if alarm is None or left >= alarm+35
                          else "0-20" if left < alarm+20 else "20-35")
                name = "unknown" if section is None else str(section)
                key = version, name, row["manual"], row["mode"], window
                b = bucket(key)
                b["attempts"].add(attempt)
                b["seconds"] += right-left
                b["entries"] += int(left == t and (not i or section != previous))
                if last:
                    outcome = row.get("outcome")
                    b["caught"] += outcome == "caught"
                    b["lost"] += outcome == "route_lost"
                    b["censored"] += outcome not in ("caught", "route_lost")
                elif right == stop and section is not None:
                    nxt = run[i+1]
                    b["advanced"] += (nxt.get("confirmed") is True and
                                      type(nxt.get("section")) is int and
                                      nxt["section"] == section+1)
            previous = section
        if run[-1].get("outcome") == "caught" and known is not None:
            # A capture usually follows losing the place: keep the last known section visible.
            b = bucket((version, str(known), *key[2:]))
            b["caught_last_known"] += 1
    result = []
    for key in sorted(buckets):
        b = buckets[key]
        b["attempts"] = len(b["attempts"])
        b["small"] = b["attempts"] < 5
        b["caught_per_min"] = (60*b["caught"]/b["seconds"]
                               if b["seconds"] and not b["small"]
                               and b["section"] != "unknown" else None)
        result.append(b)
    return result


def from_play(journal, version, attempt, marks, outcome, manual=False):
    """One play.py journal as normalized rows. Section: how many marks (route nodes) are behind."""
    begin = next(e["t"] for e in journal if e["event"] == "start")
    out, hidden, fleeing, place = [], False, False, None
    for e in journal:
        kind = e["event"]
        if kind == "follow":
            fleeing = bool(e.get("fleeing"))
            place = e.get("points") is not None and not e.get("search"), sum(e["place"] >= m for m in marks)
        elif kind == "hide_entered":
            hidden = True
        elif kind in ("hide_left", "hide_failed"):
            hidden = False
        elif kind not in ("danger_cue", "route_end"):
            continue
        if place is None:
            continue
        row = dict(version=version, attempt=attempt, manual=manual, t=round(e["t"]-begin, 3),
                   mode="hide" if hidden else "escape" if fleeing else "normal",
                   confirmed=place[0], section=place[1])
        if kind == "danger_cue":
            row["alarm"] = True
        if out and row["t"] <= out[-1]["t"]:       # same moment: the later state wins, the alarm is kept
            row["t"] = out[-1]["t"]
            out[-1].update(row)
        else:
            out.append(row)
        if kind == "route_end":
            break
    if out:
        out[-1]["outcome"] = outcome
    return out


def read_series(folder, version, marks):
    """Valid attempts of one series.py folder."""
    from pathlib import Path
    for attempt in sorted((Path(folder)/"valid").iterdir()):
        with (attempt/"play.jsonl").open(encoding="utf-8") as file:
            journal = [json.loads(line) for line in file if line.strip()]
        outcome = json.loads((attempt/"result.json").read_text(encoding="utf-8"))["outcome"]
        yield from from_play(journal, version, f"{Path(folder).name}/{attempt.name}", marks, outcome)


if __name__ == "__main__":
    if len(sys.argv) > 1:      # python risk_map.py version 207,346,470 runs/series ...
        marks = tuple(int(m) for m in sys.argv[2].split(","))
        data = analyze(r for folder in sys.argv[3:] for r in read_series(folder, sys.argv[1], marks))
    else:
        data = analyze(json.loads(line) for line in sys.stdin if line.strip())
    if data:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    for window in ("background", "0-20", "20-35"):
        subset = [b for b in data if b["window"] == window]
        print(window, sum(b["caught"] for b in subset), "captures /",
              sum(b["seconds"] for b in subset), "seconds", file=sys.stderr)
