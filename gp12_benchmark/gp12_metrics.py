"""GP-12-3way v1 — metrics + gates from raw runner output.

Definitions (fixed in the test plan; operationalised here and in the manifest):
- False fix (valid frame): a returned Fix whose node != true node, or whose
  node is outside the span. A Fix on a negative frame is a false fix too.
- Correct node: returned Fix with node == true node (valid frames only).
- Angle error at correct node: |Fix.error - true yaw| degrees.
- Loss (fixable sequences: 1-7 and 10): no correct Fix in the sequence, or a
  None on a valid frame after the first correct Fix.
- Reacquisition (scenario 10 only): loss_time = timestamp of the last correct
  Fix before the occlusion (frames 100-199), or the occlusion start if there
  was none; reacq_time = timestamp of the first correct Fix at/after frame
  200, or the last frame timestamp if never (censored; flagged).
- Failed sequence (error / step timeout > 5 s): stops at the failure; frames
  after it count as no-fix; the sequence counts as a loss; false fixes before
  the failure still count.
- Gates (pooled over the 3 hold-out seeds):
  1. zero false fixes on negative hold-out frames (sc. 8, 9, occl. frames of 10)
  2. false fixes on valid frames <= baseline
  3. correct-node share >= baseline
  4. angle p95 <= baseline angle p95
  5. mean reacquisition time (censored) <= baseline
- Ranking among gate-passers: p95 step latency, then CPU/RSS. A p95 gap
  counts only if it exceeds the max-min spread of the per-seed p95s.

Usage: gp12_metrics.py --manifest MANIFEST.json --raw BASE.json A.json B.json C.json --out AGGREGATES.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

FIXABLE = ["textures", "repeating", "yaw-shift", "foreground", "stale-masks",
           "drift", "sharp-turns", "occlusion-recovery"]
NEGATIVE_SCENARIOS = ["blackout", "cut-no-anchor"]
DT = 1.0 / 30.0


def pct(a, q):
    a = np.asarray(a, dtype=float)
    if len(a) == 0:
        return None
    return float(np.percentile(a, q))


def analyse(raw, manifest):
    gt_all = manifest["gt"]
    per_seed = {}
    tot = {
        "valid_frames": 0, "neg_frames": 0,
        "false_valid": 0, "false_neg": 0, "span_violations": 0,
        "weak_fixes": 0, "correct": 0,
        "angle_err": [], "wall_ms": [], "cpu_ms": [],
        "losses": 0, "fixable_sequences": 0, "failed_sequences": 0,
        "reacq": [], "reacq_censored": 0,
    }
    for seed, scenarios in raw["seeds"].items():
        s = {"valid_frames": 0, "neg_frames": 0, "false_valid": 0, "false_neg": 0,
             "correct": 0, "angle_err": [], "wall_ms": [], "cpu_ms": [],
             "losses": 0, "reacq": []}
        for name, seq in scenarios.items():
            gt = gt_all[f"{seed}/{name}"]
            frames = seq["frames"]
            if seq.get("failed"):
                tot["failed_sequences"] += 1
            fixable = name in FIXABLE
            if fixable:
                tot["fixable_sequences"] += 1
            first_correct = None
            last_correct_before_occl = None
            lost = False
            never_correct = True
            for idx, rec in enumerate(frames):
                g = gt[idx]
                fix = rec["fix"]
                s["wall_ms"].append(rec["wall_ms"])
                s["cpu_ms"].append(rec["cpu_ms"])
                tot["wall_ms"].append(rec["wall_ms"])
                tot["cpu_ms"].append(rec["cpu_ms"])
                if fix is not None and fix[1] < 14:
                    tot["weak_fixes"] += 1
                if g["valid"]:
                    s["valid_frames"] += 1
                    tot["valid_frames"] += 1
                    if fix is None:
                        if first_correct is not None:
                            lost = True
                    elif fix[0] == g["node"]:
                        never_correct = False
                        s["correct"] += 1
                        tot["correct"] += 1
                        err = abs(fix[2] - g["yaw"])
                        s["angle_err"].append(err)
                        tot["angle_err"].append(err)
                        if first_correct is None:
                            first_correct = idx
                        if name == "occlusion-recovery" and idx < 100:
                            last_correct_before_occl = idx
                    else:
                        tot["false_valid"] += 1
                        s["false_valid"] += 1
                        if fix[0] not in g["span"]:
                            tot["span_violations"] += 1
                else:
                    s["neg_frames"] += 1
                    tot["neg_frames"] += 1
                    if fix is not None:
                        tot["false_neg"] += 1
                        s["false_neg"] += 1
            # unprocessed frames (failed sequence) count as no-fix
            if seq.get("failed") and len(frames) < seq["n_frames"]:
                for idx in range(len(frames), seq["n_frames"]):
                    g = gt[idx]
                    if g["valid"]:
                        s["valid_frames"] += 1
                        tot["valid_frames"] += 1
                        if first_correct is not None:
                            lost = True
                    else:
                        s["neg_frames"] += 1
                        tot["neg_frames"] += 1
            if fixable and (never_correct or lost):
                tot["losses"] += 1
                s["losses"] += 1
            if name == "occlusion-recovery":
                loss_t = (last_correct_before_occl * DT
                          if last_correct_before_occl is not None else 100 * DT)
                reacq_t, censored = None, False
                for idx, rec in enumerate(frames):
                    if idx < 200:
                        continue
                    g = gt[idx]
                    if g["valid"] and rec["fix"] is not None and rec["fix"][0] == g["node"]:
                        reacq_t = idx * DT
                        break
                if reacq_t is None:
                    reacq_t = (seq["n_frames"] - 1) * DT
                    censored = True
                    tot["reacq_censored"] += 1
                tot["reacq"].append(reacq_t - loss_t)
                s["reacq"].append(reacq_t - loss_t)
        s["wall_p95"] = pct(s["wall_ms"], 95)
        s["wall_p50"] = pct(s["wall_ms"], 50)
        s["cpu_p95"] = pct(s["cpu_ms"], 95)
        s["correct_share"] = s["correct"] / s["valid_frames"] if s["valid_frames"] else None
        s["angle_p95"] = pct(s["angle_err"], 95)
        per_seed[seed] = s
    tot["correct_share"] = tot["correct"] / tot["valid_frames"] if tot["valid_frames"] else None
    tot["angle_p50"] = pct(tot["angle_err"], 50)
    tot["angle_p95"] = pct(tot["angle_err"], 95)
    tot["wall_p50"] = pct(tot["wall_ms"], 50)
    tot["wall_p95"] = pct(tot["wall_ms"], 95)
    tot["cpu_p50"] = pct(tot["cpu_ms"], 50)
    tot["cpu_p95"] = pct(tot["cpu_ms"], 95)
    tot["mean_reacq"] = float(np.mean(tot["reacq"])) if tot["reacq"] else None
    tot["rss_max_mb"] = raw.get("rss_max_mb")
    tot["rss_start_mb"] = raw.get("rss_start_mb")
    tot["failures"] = raw.get("failures", [])
    tot["per_seed"] = per_seed
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--raw", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    results = {}
    for path in args.raw:
        raw = json.loads(Path(path).read_text())
        results[raw["label"]] = analyse(raw, manifest)

    base = results["BASE"]
    gates = {}
    for label, r in results.items():
        if label == "BASE":
            continue
        g = {
            "1_zero_false_neg": r["false_neg"] == 0,
            "2_false_valid_le_base": r["false_valid"] <= base["false_valid"],
            "3_correct_share_ge_base": (
                r["correct_share"] is not None and base["correct_share"] is not None
                and r["correct_share"] >= base["correct_share"]),
            "4_angle_p95_le_base": (
                r["angle_p95"] is not None and base["angle_p95"] is not None
                and r["angle_p95"] <= base["angle_p95"]),
            "5_reacq_le_base": (
                r["mean_reacq"] is not None and base["mean_reacq"] is not None
                and r["mean_reacq"] <= base["mean_reacq"]),
        }
        g["all"] = all(g.values())
        gates[label] = g

    # ranking among passers: p95 wall latency; a gap counts only if it exceeds
    # the max-min spread of the per-seed p95s
    order = ["BASE"] + [l for l in results if l != "BASE"]
    ranking = []
    for label in order:
        r = results[label]
        p95s = [s["wall_p95"] for s in r["per_seed"].values() if s["wall_p95"] is not None]
        ranking.append({
            "label": label, "wall_p95": r["wall_p95"],
            "per_seed_wall_p95": p95s,
            "p95_spread": (max(p95s) - min(p95s)) if p95s else None,
            "cpu_p95": r["cpu_p95"], "rss_max_mb": r["rss_max_mb"],
            "gates_pass": gates.get(label, {}).get("all"),
        })

    out = {"results": results, "gates": gates, "ranking": ranking}
    Path(args.out).write_text(json.dumps(out))

    def fmt(x, nd=2):
        return "n/a" if x is None else f"{x:.{nd}f}"

    print(f"{'metric':28s} " + " ".join(f"{l:>10s}" for l in order))
    rows = [
        ("false fixes valid", lambda r: r["false_valid"], 0),
        ("false fixes negative", lambda r: r["false_neg"], 0),
        ("span violations", lambda r: r["span_violations"], 0),
        ("weak fixes (<14 pts)", lambda r: r["weak_fixes"], 0),
        ("correct-node share", lambda r: r["correct_share"], 3),
        ("angle err p50 (deg)", lambda r: r["angle_p50"], 2),
        ("angle err p95 (deg)", lambda r: r["angle_p95"], 2),
        ("losses (of fixable)", lambda r: f"{r['losses']}/{r['fixable_sequences']}", None),
        ("failed sequences", lambda r: r["failed_sequences"], 0),
        ("mean reacq (s)", lambda r: r["mean_reacq"], 2),
        ("reacq censored", lambda r: r["reacq_censored"], 0),
        ("wall p50 (ms)", lambda r: r["wall_p50"], 2),
        ("wall p95 (ms)", lambda r: r["wall_p95"], 2),
        ("cpu p95 (ms)", lambda r: r["cpu_p95"], 2),
        ("peak RSS (MB)", lambda r: r["rss_max_mb"], 0),
    ]
    for name, fn, nd in rows:
        cells = []
        for l in order:
            v = fn(results[l])
            cells.append(f"{v:>10}" if nd is None else (f"{v:>10.0f}" if nd == 0 else f"{v:>10.{nd}f}" if v is not None else f"{'n/a':>10}"))
        print(f"{name:28s} " + " ".join(cells))
    print()
    for label, g in gates.items():
        print(f"gates {label}: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in g.items()))
    print()
    for r in ranking:
        print(f"rank {r['label']}: wall_p95={fmt(r['wall_p95'])} ms, "
              f"per-seed p95={[round(x, 1) for x in r['per_seed_wall_p95']]}, "
              f"spread={fmt(r['p95_spread'])} ms, cpu_p95={fmt(r['cpu_p95'])} ms, "
              f"rss_max={fmt(r['rss_max_mb'], 0)} MB, gates={'PASS' if r['gates_pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
