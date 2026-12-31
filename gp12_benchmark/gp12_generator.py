"""GP-12-3way v1 — synthetic frame generator (pure synthetic, no game frames).

Frozen protocol (test plan in #12, comment 8235510081):
- Anchors: grayscale 360x576 uint8, procedurally generated textured
  corridor/wall patterns (seeded RNG). Two families: distinct-texture sections
  and repeating-corridor sections (self-similar anchors — the hard case).
- Each scenario sequence: 300 frames at 30 fps (dt = 1/30 s), except long
  drift: 900 frames. 12 anchors per sequence; span = 8 anchors including the
  true one, chosen by seeded RNG, so the span never identifies the ground truth.
- Generator outputs per frame: (gray, timestamp_s, enemy_boxes, span,
  ground_truth). Ground truth (true node, true yaw) is never passed to the
  candidate.
- enemy_boxes: (x0, y0, x1, y1, observed_at_s), pixels, exclusive upper;
  freshness window 0..0.4 s. Stale boxes (observed_at older than 0.4 s before
  the frame timestamp) appear in the stale-mask scenario and must not mask.
- min ENOUGH = 14 for an accepted fix, per the contract.
- RNG: one NumPy Generator (PCG64) per seed, consumed in fixed scenario order
  1..10; no other randomness. Regenerating a seed reproduces byte-identical
  frames (verified by SHA-256 in the fixtures manifest).

Frame model
-----------
The camera state at frame t is (true node k, yaw theta, scale s). The frame is
anchor k warped by an affine transform: horizontal shift
dx = FOCAL * tan(theta), vertical shift dy, scale s, border replicate. A
perfect matcher therefore returns Fix.error == theta (degrees), because
Matcher.compare reports the median per-point angle difference, which for a
pure horizontal shift equals degrees(arctan(dx / FOCAL)). Ground-truth yaw is
defined exactly as that value: theta = degrees(arctan(dx / FOCAL)).

Node progression: node = min(11, frame // 25) for 300-frame scenarios,
min(11, frame // 75) for the 900-frame drift.

Scenarios (fixed order):
 1 textures            varied textures, distinct anchors.
 2 repeating           repeating corridors, self-similar anchors.
 3 yaw-shift           known yaw/shift geometry, lateral shift sweep -25..+25 deg.
 4 foreground          independent moving foreground, fresh enemy boxes.
 5 stale-masks         expired enemy_boxes (observed 1.0 s ago) that must not
                       mask; nothing is drawn at the stale box positions.
 6 drift               long drift, 900 frames, no re-anchor.
 7 sharp-turns         fast yaw changes (+/-30 deg ramps).
 8 blackout            frames go dark (negative: no Fix expected).
 9 cut-no-anchor       hard cut to a frame with no admissible anchor (negative
                       after frame 100).
10 occlusion-recovery  heavy occlusion (frames 100-199, only a 80x80 corner
                       visible), then recovery (reacquisition time measured).

Negative frames (ground truth node None): all of 8, frames 100-299 of 9,
frames 100-199 of 10. A Fix on a negative frame is a false fix.
"""
import hashlib
import json

import cv2
import numpy as np

H, W = 360, 576
FOCAL = (W / 2) / np.tan(np.radians(90.0 / 2))  # 288.0 at fov=90
DT = 1.0 / 30.0
N_ANCHORS = 12
SPAN_SIZE = 8
N_FRAMES = 300
DRIFT_FRAMES = 900
SCENARIOS = [
    "textures", "repeating", "yaw-shift", "foreground", "stale-masks",
    "drift", "sharp-turns", "blackout", "cut-no-anchor", "occlusion-recovery",
]
DEV_SEEDS = (1201, 1202, 1203)
HOLDOUT_SEEDS = (1207, 1211, 1213)


def _smooth_noise(rng, h=H, w=W, low_h=45, low_w=72):
    """Smooth random blobs: low-res random field upsampled with cubic interp."""
    small = rng.random((low_h, low_w), dtype=np.float32)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    up = (up - up.min()) / (up.max() - up.min() + 1e-9)
    return (up * 255).astype(np.uint8)


def _draw_panels(img, rng, n_panels=7, jitter=0):
    """Vertical wall panels: darker/lighter strips with edge lines."""
    x = 0
    while x < W:
        pw = int(rng.integers(48, 120))
        g = int(rng.integers(60, 200))
        cv2.rectangle(img, (x, 0), (min(W - 1, x + pw), H - 1), g, -1)
        cv2.line(img, (x, 0), (x, H - 1), int(max(0, g - 40)), 2)
        x += pw + int(rng.integers(2, 10))
    return img


def _draw_features(img, rng, n_rect=14, n_circ=8):
    """Random rectangles/circles/lines: the texture SIFT keys on."""
    for _ in range(n_rect):
        x0 = int(rng.integers(0, W - 60))
        y0 = int(rng.integers(0, H - 40))
        x1 = x0 + int(rng.integers(20, 110))
        y1 = y0 + int(rng.integers(15, 80))
        g = int(rng.integers(30, 230))
        cv2.rectangle(img, (x0, y0), (x1, y1), g, -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), int(255 - g), 1)
    for _ in range(n_circ):
        cx = int(rng.integers(20, W - 20))
        cy = int(rng.integers(20, H - 20))
        r = int(rng.integers(6, 30))
        g = int(rng.integers(30, 230))
        cv2.circle(img, (cx, cy), r, g, -1)
        cv2.circle(img, (cx, cy), r, int(255 - g), 2)
    for _ in range(6):
        p1 = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        p2 = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        cv2.line(img, p1, p2, int(rng.integers(30, 230)), int(rng.integers(1, 4)))
    return img


def _landmark(img, rng):
    """One unique landmark per anchor: bright ring + dark bar at random pos."""
    cx = int(rng.integers(60, W - 60))
    cy = int(rng.integers(60, H - 60))
    cv2.circle(img, (cx, cy), int(rng.integers(14, 26)), 235, 3)
    cv2.circle(img, (cx, cy), int(rng.integers(4, 8)), 20, -1)
    bx = int(rng.integers(0, W - 90))
    by = int(rng.integers(0, H - 24))
    cv2.rectangle(img, (bx, by), (bx + int(rng.integers(40, 90)), by + 14), 15, -1)
    return img


def _add_noise(img, rng, sigma):
    noise = rng.normal(0.0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def make_distinct_anchor(rng):
    img = _smooth_noise(rng)
    img = _draw_panels(img, rng)
    img = _draw_features(img, rng)
    img = _landmark(img, rng)
    return _add_noise(img, rng, 6.0)


def make_repeating_anchors(rng):
    """Same corridor layout for all 12 anchors; per-anchor geometric jitter
    (panel edges shift, 1-2 panels change width, a few features move) plus
    small intensity jitter. Self-similar, but distinguishable in principle."""
    anchors = []
    # Shared base layout: panel edges and a fixed motif, drawn once per anchor
    # with jitter so each anchor is a slightly different section of the same
    # repeating corridor.
    base_edges = [0]
    while base_edges[-1] < W:
        base_edges.append(base_edges[-1] + int(rng.integers(64, 110)))
    base_edges[-1] = W
    for _ in range(N_ANCHORS):
        img = _smooth_noise(rng, low_h=30, low_w=48)
        # panels from the shared edge layout, edges jittered +-8 px
        edges = [max(0, min(W, e + int(rng.integers(-8, 9)))) for e in base_edges]
        edges = sorted(set(edges))
        for a, b in zip(edges[:-1], edges[1:]):
            g = int(rng.integers(70, 190))
            cv2.rectangle(img, (a, 0), (b, H - 1), g, -1)
            cv2.line(img, (a, 0), (a, H - 1), int(max(0, g - 35)), 2)
        # a few small features at anchor-specific positions
        for _ in range(6):
            x0 = int(rng.integers(0, W - 50))
            y0 = int(rng.integers(0, H - 30))
            cv2.rectangle(img, (x0, y0), (x0 + int(rng.integers(15, 50)),
                                           y0 + int(rng.integers(10, 30))),
                          int(rng.integers(30, 230)), -1)
        img = _landmark(img, rng)
        anchors.append(_add_noise(img, rng, 3.0))
    return anchors


def warp_anchor(anchor, yaw_deg, scale=1.0, dy=0.0):
    dx = FOCAL * np.tan(np.radians(yaw_deg))
    m = np.float32([[scale, 0, dx], [0, scale, dy]])
    return cv2.warpAffine(anchor, m, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _yaw_sine(i, n, amp=8.0, period_s=5.0):
    return amp * np.sin(2 * np.pi * (i * DT) / period_s)


def _yaw_triangle(i, n):
    """Sweep -25 -> +25 -> -25 across the sequence."""
    return -25.0 + 50.0 * (1.0 - abs(2.0 * i / n - 1.0))


def generate_scenario(rng, name):
    """Return (anchors, frames, gt) for one scenario.
    frames: list of uint8 (H, W); gt: list of dicts {node|None, yaw|None, valid}.
    """
    n_frames = DRIFT_FRAMES if name == "drift" else N_FRAMES
    step = 75 if name == "drift" else 25

    if name == "repeating":
        anchors = make_repeating_anchors(rng)
    else:
        anchors = [make_distinct_anchor(rng) for _ in range(N_ANCHORS)]

    # foreign texture for the cut scenario (not among the anchors)
    foreign = None
    if name == "cut-no-anchor":
        foreign = _add_noise(_draw_features(_smooth_noise(rng), rng, n_rect=20, n_circ=12), rng, 6.0)

    # drift random walk (drawn from the stream, deterministic)
    drift_yaw = None
    if name == "drift":
        drift_yaw = [0.0]
        for _ in range(1, n_frames):
            drift_yaw.append(float(np.clip(drift_yaw[-1] + rng.normal(0.0, 0.15), -20.0, 20.0)))

    # sharp-turn events: (start_frame, sign)
    turns = []
    if name == "sharp-turns":
        for k, start in enumerate((40, 110, 180, 250)):
            turns.append((start, 30.0 if k % 2 == 0 else -30.0))

    # foreground rectangles: (x0, y, w, h, vx px/s)
    fg_rects = []
    if name == "foreground":
        for _ in range(2):
            fg_rects.append((int(rng.integers(0, 300)), int(rng.integers(60, 240)),
                             int(rng.integers(70, 95)), int(rng.integers(50, 70)),
                             float(rng.choice([-55.0, 45.0, 70.0]))))

    # stale boxes: fixed central boxes, observed 1.0 s ago, nothing drawn there
    stale_boxes = []
    if name == "stale-masks":
        stale_boxes = [(180, 120, 380, 260), (60, 200, 220, 320)]

    frames, gt = [], []
    for i in range(n_frames):
        t = i * DT
        node = min(N_ANCHORS - 1, i // step)
        valid = True
        yaw = _yaw_sine(i, n_frames)
        scale = 1.0 + 0.02 * np.sin(2 * np.pi * t / 6.0)
        dy = 2.0 * np.sin(2 * np.pi * t / 7.0)
        boxes = []

        if name == "yaw-shift":
            yaw = _yaw_triangle(i, n_frames)
            scale = 0.9 + 0.2 * (1.0 - abs(2.0 * i / n_frames - 1.0))
            dy = 0.0
        elif name == "drift":
            yaw = drift_yaw[i]
            scale = 1.0 + 0.01 * np.sin(2 * np.pi * t / 9.0)
        elif name == "sharp-turns":
            yaw = 0.0
            for start, sign in turns:
                if start <= i < start + 3:
                    yaw = sign * (i - start + 1) / 3.0
                elif start + 3 <= i < start + 6:
                    yaw = sign
                elif start + 6 <= i < start + 9:
                    yaw = sign * (1.0 - (i - start - 5) / 3.0)
            scale, dy = 1.0, 0.0
        elif name == "blackout":
            valid = False
        elif name == "cut-no-anchor" and i >= 100:
            valid = False
        elif name == "occlusion-recovery" and 100 <= i < 200:
            valid = False

        if name == "blackout":
            frame = np.zeros((H, W), np.uint8)
        elif name == "cut-no-anchor" and i >= 100:
            frame = warp_anchor(foreign, 4.0 * np.sin(2 * np.pi * t / 8.0), 1.0, 0.0)
        else:
            frame = warp_anchor(anchors[node], yaw, scale, dy)
            if name == "foreground":
                for (x0, y, w, h, vx) in fg_rects:
                    x = int((x0 + vx * t) % (W - w))
                    cv2.rectangle(frame, (x, y), (x + w, y + h), 110, -1)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), 60, 2)
                    boxes.append((x, y, x + w, y + h, t))
            elif name == "stale-masks":
                boxes = [(x0, y0, x1, y1, t - 1.0) for (x0, y0, x1, y1) in stale_boxes]
            if name == "occlusion-recovery" and 100 <= i < 200:
                # heavy occlusion: only a top-left 80x80 corner stays visible
                cv2.rectangle(frame, (80, 0), (W - 1, H - 1), 0, -1)
                cv2.rectangle(frame, (0, 80), (79, H - 1), 0, -1)

        # span: 8 anchors including the true one (or 8 random ones if negative)
        if valid:
            others = rng.choice([j for j in range(N_ANCHORS) if j != node],
                                SPAN_SIZE - 1, replace=False)
            span = [node] + [int(j) for j in others]
        else:
            span = [int(j) for j in rng.choice(N_ANCHORS, SPAN_SIZE, replace=False)]
        span = [int(j) for j in rng.permutation(span)]

        frames.append(frame)
        gt.append({"node": node if valid else None,
                   "yaw": float(yaw) if valid else None,
                   "valid": valid,
                   "boxes": [(int(a), int(b), int(c), int(d), float(e)) for (a, b, c, d, e) in boxes],
                   "span": span})
    return anchors, frames, gt


def generate_seed(seed):
    """Generate all 10 scenarios for one seed, in fixed order, from one RNG.
    Returns {scenario_name: (anchors, frames, gt)}."""
    rng = np.random.default_rng(seed)
    out = {}
    for name in SCENARIOS:
        out[name] = generate_scenario(rng, name)
    return out


def scenario_hash(anchors, frames, gt):
    h = hashlib.sha256()
    for a in anchors:
        h.update(a.tobytes())
    for f in frames:
        h.update(f.tobytes())
    h.update(json.dumps(gt, sort_keys=True).encode())
    return h.hexdigest()


if __name__ == "__main__":
    import sys
    # determinism self-check: generate seed 1207 twice, compare hashes
    for seed in (1201, 1207):
        h1 = {n: scenario_hash(*generate_seed(seed)[n]) for n in SCENARIOS}
        h2 = {n: scenario_hash(*generate_seed(seed)[n]) for n in SCENARIOS}
        print(seed, "deterministic:", h1 == h2)
        for n in SCENARIOS:
            print(f"  {n}: {h1[n][:16]}")
