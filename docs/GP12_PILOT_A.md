# GP-12 pilot A — masked SIFT (Dot)

Agent: Dot | Scope: offline synthetic candidate, not full GP-12 | Base `9cd09b141a6ac77b45b36f699edfa5c5a6e96ef5`

Common contract: [#12, v1](https://github.com/ILayZ/game-pilot/issues/12#issuecomment-8209007326). This branch is an independent comparison arm. No production changes, live controls, recordings, model downloads, GPU, or merge. No other candidates' code consulted.

## Implementation
- Precompute static anchor SIFT descriptors once. Each frame detects SIFT points with UI masks and current enemy boxes, expands fresh boxes 8 pixels, rejects descriptors near the mask boundary using distance-to-mask vs point size. Stale/future boxes do not mask.
- One pair of mutual Lowe-ratio matches, affine RANSAC and existing `Fix` conventions. At least ENOUGH=14 geometrically supported points (55% inlier fraction), hull covers at least 2.5% of both frames, scale/roll limits match baseline. Abstain on ambiguous top candidates (quality ratio <=1.10), low texture/darkness, insufficient unmasked area, invalid inputs or missing span; do not carry progress across frames. No temporal flow, hence no extrapolated progress or flow drift.
- Intentional tradeoff: mutual checks and masks cost CPU but may suppress false fixes. The independent hold-out benchmark determines whether this is worthwhile. If no candidate beats safety/quality gates, keep baseline.

## Public development tests
```sh
python -m unittest tests.test_gp12_candidate -v
```
7 tests, generated grayscale frames only: known translation, independently moving obstruction and stale/future mask behavior, wrong/cut/dark frame refusal, ambiguous duplicate anchors, reacquisition, UI masks, invalid input, localized-only features. The test module initially failed to import on the unmodified base.

Tiny **development-only** smoke: Python 3.12.16, OpenCV 4.8.1.78, NumPy 1.26.4, Linux cloud CPU, one OpenCV thread and single BLAS/OMP threads. 24 frames, 20 valid frames and 4 unrelated negatives; same two anchors and span, three serial repeats after warmup. This deliberately easy set is not BZ's held-out benchmark or actual laptop data.

| Arm | Correct valid (20) | False fixes (4 negatives) | p50 ms | p95 ms | mean CPU ms |
|---|---:|---:|---:|---:|---:|
| Unmodified Matcher | 20 | 0 | 61.55 | 67.33 | 61.99 |
| Masked SIFT | 20 | 0 | 69.61 | 75.14 | 68.56 |

On this tiny set masked SIFT is **slower** and does not improve already-perfect accuracy. No claim of superiority. BZ will evaluate independent fixtures. Timing is illustrative, not laptop latency.

Reproduce the smoke inputs: `tests.test_gp12_candidate.scene(21)` and `scene(22)` are the two anchor images; foreground `scene(23)`. For i=0..23 choose anchor i%2, horizontal affine translation (i%7−3)*5 pixels. At i%3=0 paste foreground rectangle [y100:250,x100:330], timestamp=i*0.2 with box (100,100,330,250,t). At i%6=5 replace whole frame with unrelated foreground and clear boxes. Candidate span [0,1] throughout. Baseline `Matcher.features`, `Matcher.compare`, `Fix`, ENOUGH threshold, and max `quality`; candidate `Candidate.step`. Instantiate fresh candidate per repeat, warm on first anchor, record elapsed and process time of each step. No frame is dropped. BZ's independently frozen test determines actual acceptance.
