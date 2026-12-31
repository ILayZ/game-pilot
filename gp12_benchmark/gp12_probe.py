"""Quick probe: baseline Matcher on dev seed 1201, a few scenarios.
Checks the fixtures are solvable (baseline fixes most valid frames) and
measures per-step latency to size the full run. Not part of the measurement.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "work" / "base_repo"))

import gp12_generator as gen
from gp12_runner import load_candidate

SEED = 1201
PROBE = ["textures", "repeating", "blackout", "cut-no-anchor", "occlusion-recovery"]

data = gen.generate_seed(SEED)
factory = load_candidate("BASE", str(HERE / "work" / "base_repo"))
for name in PROBE:
    anchors, frames, gt = data[name]
    cand = factory(anchors, fov=90.0)
    walls, correct, false_valid, false_neg, errs = [], 0, 0, 0, []
    for idx, (frame, g) in enumerate(zip(frames, gt)):
        t0 = time.perf_counter()
        fix = cand.step(frame, idx * gen.DT, g["boxes"], g["span"])
        walls.append((time.perf_counter() - t0) * 1000)
        if g["valid"]:
            if fix is None:
                pass
            elif fix.node == g["node"]:
                correct += 1
                errs.append(abs(fix.error - g["yaw"]))
            else:
                false_valid += 1
        else:
            if fix is not None:
                false_neg += 1
    n_valid = sum(1 for g in gt if g["valid"])
    n_neg = len(gt) - n_valid
    print(f"{name:20s} valid={n_valid} correct={correct} ({correct / max(n_valid, 1):.2%}) "
          f"false_valid={false_valid} false_neg={false_neg}/{n_neg} "
          f"angle p50={np.percentile(errs, 50) if errs else float('nan'):.2f} "
          f"p95={np.percentile(errs, 95) if errs else float('nan'):.2f} "
          f"wall p50={np.percentile(walls, 50):.1f}ms p95={np.percentile(walls, 95):.1f}ms")
