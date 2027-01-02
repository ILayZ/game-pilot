"""Historical GP-42 coverage from an already exported attempt index, not a simulator.

Use the same route name AND node count; strata are recorded metadata, not
verified configuration fingerprints. No per-run records, game media or labels
are emitted. This never selects a held-out split or qualifies a live policy.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = (
    "run,route,route_nodes,start_place,last_place,max_place,seconds,outcome,"
    "confirmed,grabs,flees,hides,alerts,series,arm,main_commit,valid,frames,"
    "frames_published,start_room_checked"
).split(",")
MILESTONES = (100, 161, 176, 207)
OUTCOMES = {"done", "lost", "stopped", "caught", "press_failed"}


def coverage(raw, expected_sha, route, nodes):
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha.lower():
        raise ValueError("index SHA-256 mismatch")
    if not route or nodes <= MILESTONES[-1]:
        raise ValueError("choose a named route spanning node 207")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    if reader.fieldnames != FIELDS:
        raise ValueError("unexpected index schema")
    excluded = Counter()
    groups = defaultdict(Counter)
    inventory = Counter()
    ids = set()
    for row in reader:
        if None in row or None in row.values():
            raise ValueError("incomplete or excess CSV fields")
        run = row["run"]
        if not re.fullmatch(r"[0-9]{8}_[0-9]{6}", run) or run in ids:
            raise ValueError("invalid or duplicate run ID")
        ids.add(run)
        if row["valid"] not in {"0", "1"}:
            raise ValueError("unknown validity")
        if row["valid"] == "0":
            excluded["invalid"] += 1
            continue
        if row["route"] != route or int(row["route_nodes"]) != nodes:
            excluded["other_route_or_length"] += 1
            continue
        start, last, peak = (float(row[k]) for k in ("start_place", "last_place", "max_place"))
        if not all(math.isfinite(x) and 0 <= x < nodes for x in (start, last, peak)):
            raise ValueError("invalid recorded location")
        if peak < max(start, last):
            raise ValueError("inconsistent recorded peak")
        if start >= 30:
            excluded["not_start_proxy"] += 1
            continue
        if row["outcome"] not in OUTCOMES:
            raise ValueError("unknown outcome")
        if row["frames_published"] not in {"0", "1"} or row["start_room_checked"] not in {"", "0", "1"}:
            raise ValueError("unknown recording coverage")
        inventory["eligible_start_proxy"] += 1
        published = row["frames_published"] == "1"
        checked = row["start_room_checked"] == "1"
        inventory["frames_published"] += int(published)
        inventory["frames_start_room_checked"] += int(published and checked)
        # Missing series/arm or version are not homogeneous strata.
        if not all(row[k].strip() for k in ("series", "arm", "main_commit")):
            inventory["unknown_stratum"] += 1
            continue
        key = (run[:8], row["main_commit"], row["series"], row["arm"])
        group = groups[key]
        group["attempts"] += 1
        group["published_frames"] += int(published)
        group["checked_start_frames"] += int(published and checked)
        for milestone in MILESTONES:
            group[f"estimated_reached_{milestone}"] += int(peak >= milestone)
        group[f"outcome_{row['outcome']}"] += 1
        if 161 <= last < 176:
            group[f"ended_161_175_{row['outcome']}"] += 1

    return {
        "index_sha256": digest,
        "rows": len(ids),
        "route": route,
        "route_nodes": nodes,
        "start_proxy": "valid=1 and 0 <= start_place < 30 (not verified start)",
        "excluded": dict(sorted(excluded.items())),
        "inventory": dict(sorted(inventory.items())),
        "strata": [
            {"date": key[0], "recorded_main": key[1], "series": key[2], "arm": key[3],
             "counts": dict(sorted(value.items()))}
            for key, value in sorted(groups.items())
        ],
        "config_verified": False,
        "holdout_selected": False,
        "live_eligible": False,
        "warning": "Historical coverage only. No causal A/B, physical ground truth or "
                   "independent validation. Recorded main/arm/series do not certify flags, "
                   "route hashes, changes or session provenance. Missing strata are inventory only.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, help="Local CSV path, or - for stdin")
    parser.add_argument("--sha256", required=True, help="Expected SHA-256 of exact input bytes")
    parser.add_argument("--route", required=True)
    parser.add_argument("--nodes", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        raw = sys.stdin.buffer.read() if args.index == "-" else Path(args.index).read_bytes()
        result = coverage(raw, args.sha256, args.route, args.nodes)
    except (OSError, ValueError, UnicodeError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
