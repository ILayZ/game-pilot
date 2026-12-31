"""GP-12-3way v1 — benchmark runner.

One subprocess per candidate (baseline Matcher included), so each candidate
runs isolated, with its own clean RSS measurement. The runner regenerates the
fixtures deterministically from the committed seeds and verifies every
scenario against the fixtures manifest (SHA-256) before running it; a hash
mismatch stops the run.

Usage:
  gp12_runner.py --label BASE|A|B|C --repo-dir DIR --out RAW.json \
                 --manifest MANIFEST.json --mode verify|run

--mode verify: generate all seeds, write manifest + GT files, exit.
--mode run:    warmup (one full pass over dev seeds, not measured), then
               measured runs over hold-out seeds in order 1207, 1211, 1213.

Measurement order inside one candidate run: baseline first is handled by the
driver launching the runners in order BASE, A, B, C. Each runner: warmup,
then 3 repetitions (one per hold-out seed, in order), scenarios in fixed
order, a new Candidate object per independent sequence, same frames and same
span for every candidate.

Per-frame record: fix [node, points, error, scale] or null, wall_ms, cpu_ms.
Errors / step timeout (> 5 s wall) = failure for that sequence: the sequence
stops, the failure is recorded, unprocessed frames count as no-fix, the
sequence counts as a loss. Failures are never dropped.

Baseline: thin adapter over the UNMODIFIED Matcher from base (bot/route.py).
It replicates Route.match exactly: features per anchor precomputed, compare
per span anchor, best Fix with points >= ENOUGH by quality. Enemy boxes are
not an input to Matcher, so the adapter ignores them (unmodified behaviour).
"""
import argparse
import json
import os
import resource
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gp12_generator as gen  # noqa: E402

STEP_TIMEOUT_S = 5.0
DEV_SEEDS = gen.DEV_SEEDS
HOLDOUT_SEEDS = gen.HOLDOUT_SEEDS


class StepTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise StepTimeout("step() exceeded 5 s wall")


def load_candidate(label, repo_dir):
    """Return a factory: (anchors) -> candidate object with .step()."""
    repo = Path(repo_dir)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    if label == "BASE":
        from bot.route import ENOUGH, Fix, Matcher, quality

        class BaselineCandidate:
            def __init__(self, anchors, *, fov=90.0, ignore=(), messages=()):
                self.matcher = Matcher(fov=fov, ignore=ignore, messages=messages)
                self.feats = [self.matcher.features(a) for a in anchors]

            def step(self, gray, timestamp_s, enemy_boxes, span):
                now = self.matcher.features(gray)
                found = []
                for i in span:
                    r = self.matcher.compare(now, self.feats[i])
                    if r:
                        found.append(Fix(i, *r))
                cands = [f for f in found if f.points >= ENOUGH]
                return max(cands, key=quality, default=None) if cands else None

        return BaselineCandidate
    # Candidate modules: import only (no design reading); the module must
    # expose Candidate(anchors, *, fov, ignore, messages) with .step().
    import importlib
    mod = importlib.import_module("bot.gp12_candidate")
    return mod.Candidate


def run_sequence(factory, anchors, frames, gt):
    """Run one sequence. Returns (frame_records, failed, fail_reason).
    frame_records: list of {fix: [node, points, error, scale]|None,
    wall_ms, cpu_ms} in frame order; truncated at failure."""
    cand = factory(anchors, fov=90.0)
    records = []
    failed = None
    signal.signal(signal.SIGALRM, _alarm_handler)
    for idx, (frame, g) in enumerate(zip(frames, gt)):
        t0_wall = time.perf_counter()
        t0_cpu = time.process_time()
        fix = None
        try:
            signal.setitimer(signal.ITIMER_REAL, STEP_TIMEOUT_S + 0.5)
            fix = cand.step(frame, idx * gen.DT, g["boxes"], g["span"])
        except StepTimeout:
            failed = f"timeout at frame {idx} (> {STEP_TIMEOUT_S} s wall)"
            break
        except Exception as exc:  # noqa: BLE001 - any candidate error fails the sequence
            failed = f"error at frame {idx}: {type(exc).__name__}: {exc}"
            break
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        wall_ms = (time.perf_counter() - t0_wall) * 1000.0
        cpu_ms = (time.process_time() - t0_cpu) * 1000.0
        if wall_ms > STEP_TIMEOUT_S * 1000.0:
            failed = f"timeout at frame {idx} (wall {wall_ms:.0f} ms)"
            break
        records.append({
            "fix": [int(fix.node), int(fix.points), float(fix.error), float(fix.scale)]
                   if fix is not None else None,
            "wall_ms": wall_ms,
            "cpu_ms": cpu_ms,
        })
    return records, failed


def _save(out_path, payload):
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--repo-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--mode", choices=("verify", "run"), required=True)
    args = ap.parse_args()

    import psutil
    proc = psutil.Process()
    env = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "scipy": __import__("scipy").__version__,
        "psutil": psutil.__version__,
        "cpu_count": os.cpu_count(),
        "total_ram_mb": int(psutil.virtual_memory().total / 1024 / 1024),
        "cv2_threads": 1,
    }

    if args.mode == "verify":
        manifest = {"env": env, "dev_seeds": list(DEV_SEEDS),
                    "holdout_seeds": list(HOLDOUT_SEEDS),
                    "scenarios": gen.SCENARIOS, "hashes": {}, "gt": {}}
        for seed in list(DEV_SEEDS) + list(HOLDOUT_SEEDS):
            data = gen.generate_seed(seed)
            for name in gen.SCENARIOS:
                anchors, frames, gt = data[name]
                manifest["hashes"][f"{seed}/{name}"] = gen.scenario_hash(anchors, frames, gt)
                manifest["gt"][f"{seed}/{name}"] = gt
            print(f"seed {seed} generated", flush=True)
        Path(args.manifest).write_text(json.dumps(manifest))
        print("manifest written:", args.manifest, flush=True)
        return

    manifest = json.loads(Path(args.manifest).read_text())
    assert manifest["env"]["opencv"] == env["opencv"], "opencv version drift"
    assert manifest["env"]["numpy"] == env["numpy"], "numpy version drift"

    factory = load_candidate(args.label, args.repo_dir)
    out_path = Path(args.out)
    payload = {"label": args.label, "env": env, "seeds": {}, "failures": []}
    rss_start = proc.memory_info().rss / 1024 / 1024
    payload["rss_start_mb"] = rss_start
    payload["rss_max_mb"] = rss_start

    def run_pass(seeds, measured):
        for seed in seeds:
            data = gen.generate_seed(seed)
            payload["seeds"][str(seed)] = {}
            for name in gen.SCENARIOS:
                anchors, frames, gt = data[name]
                h = gen.scenario_hash(anchors, frames, gt)
                want = manifest["hashes"][f"{seed}/{name}"]
                if h != want:
                    raise SystemExit(f"HASH MISMATCH seed {seed} scenario {name}: "
                                     f"got {h[:16]} want {want[:16]} — fixtures not reproducible")
                if measured:
                    records, failed = run_sequence(factory, anchors, frames, gt)
                    rss = proc.memory_info().rss / 1024 / 1024
                    payload["rss_max_mb"] = max(payload["rss_max_mb"], rss)
                    payload["seeds"][str(seed)][name] = {
                        "frames": records,
                        "n_frames": len(frames),
                        "failed": failed,
                        "rss_after_mb": rss,
                    }
                    if failed:
                        payload["failures"].append({"seed": seed, "scenario": name,
                                                   "reason": failed})
                    _save(out_path, payload)
                    print(f"  {seed}/{name}: {len(records)}/{len(frames)} frames"
                          f"{' FAILED: ' + failed if failed else ''}", flush=True)
                else:
                    # warmup: run, discard
                    run_sequence(factory, anchors, frames, gt)
                    print(f"  warmup {seed}/{name} done", flush=True)
                del frames, anchors
            del data

    print(f"[{args.label}] warmup dev seeds {list(DEV_SEEDS)}", flush=True)
    run_pass(DEV_SEEDS, measured=False)
    print(f"[{args.label}] measured hold-out seeds {list(HOLDOUT_SEEDS)}", flush=True)
    run_pass(HOLDOUT_SEEDS, measured=True)
    _save(out_path, payload)
    print(f"[{args.label}] done. rss_max={payload['rss_max_mb']:.0f} MB "
          f"failures={len(payload['failures'])}", flush=True)


if __name__ == "__main__":
    main()
