"""Offline normalized JSONL -> CSV stdout, summary stderr. No game imports.

Each row starts a half-open observation until the next timestamp in the
same (version, attempt). Emit an unconfirmed row at loss of tracking.
Required: version (safe tag), attempt, manual (start flag), t (seconds),
mode (normal/escape/hide). Optional: confirmed + integer section, alarm
(delivered pulse), outcome (terminal GP-30 code, last row only).
Include only valid attempts or explicitly right-censored observations.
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
    for (version, attempt), run in runs.items():
        alarm = None
        previous = None
        for i, row in enumerate(run):
            t = row["t"]
            section = row.get("section")
            if row.get("confirmed") is not True or type(section) is not int or section < 0:
                section = None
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
                b = buckets.setdefault(key, dict(
                    version=version, section=name, manual=row["manual"],
                    mode=row["mode"], window=window, attempts=set(), entries=0,
                    seconds=0., caught=0, lost=0, advanced=0, censored=0))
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


if __name__ == "__main__":
    data = analyze(json.loads(line) for line in sys.stdin if line.strip())
    if data:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    for window in ("background", "0-20", "20-35"):
        subset = [b for b in data if b["window"] == window]
        print(window, sum(b["caught"] for b in subset), "captures /",
              sum(b["seconds"] for b in subset), "seconds", file=sys.stderr)
