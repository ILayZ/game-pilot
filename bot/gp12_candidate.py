"""GP-12 B. Flow transports SIFT correspondences, never a node transition."""
import math
from numbers import Integral, Real

import cv2
import numpy as np

from .route import Matcher, Fix, ENOUGH, BLACK


def valid(frame):
    return isinstance(frame, np.ndarray) and frame.shape == (360, 576) and frame.dtype == np.uint8


def number(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


class Candidate:
    def __init__(self, anchors, *, fov=90.0, ignore=(), messages=()):
        self.matcher = Matcher(fov, ignore, messages)
        self.matcher.mask = self.matcher.world.copy()
        self.previous = self.time = None
        self.age = 0
        self.refs = []
        if number(fov) and 0 < fov < 180 and self.matcher.mask.any():
            for frame in anchors:
                self.refs.append(self.matcher.features(frame) if valid(frame) else None)

    def geometry(self, node, a, b, mask):
        inside = ((b >= 0) & (b < (576, 360))).all(axis=1)
        a, b = a[inside], b[inside]
        keep = mask[b[:, 1].astype(int), b[:, 0].astype(int)] != 0
        a, b = a[keep], b[keep]
        if len(a) < ENOUGH:
            return None
        mat, good = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=6)
        if mat is None:
            return None
        scale = float(np.linalg.norm(mat[:, 0]))
        if not .4 < scale < 2.5 or mat[0, 0] <= 0 or abs(mat[1, 0]) > .25 * scale:
            return None
        good = good.ravel().astype(bool)
        if good.sum() < max(ENOUGH, .45 * len(a)):
            return None
        a, b = a[good], b[good]
        if len(np.unique(b.astype(int), axis=0)) < ENOUGH or np.any(np.ptp(b, axis=0) < (65, 40)):
            return None
        x, y = [np.degrees(np.arctan((p[:, 0]-288)/self.matcher.focal)) for p in (a,b)]
        return Fix(node, len(a), float(np.median(y-x)), scale), a, b

    def track(self, gray, mask):
        old, node, a, b = self.previous
        opts = dict(winSize=(21,21), maxLevel=3)
        new, ok, err = cv2.calcOpticalFlowPyrLK(old, gray, b, None, **opts)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, old, new, None, **opts)
        keep = (ok.ravel() & reverse.ravel()).astype(bool)
        keep &= (err.ravel() < 24) & (np.linalg.norm(back-b, axis=1) < 1)
        if keep.sum() < .5 * len(a):
            return None
        return self.geometry(node, a[keep], new[keep], mask)

    def step(self, gray, timestamp_s, enemy_boxes, span):
        try:
            result = self._step(gray, timestamp_s, enemy_boxes, tuple(span))
        except (ValueError, TypeError, IndexError, OverflowError, cv2.error):
            result = None
        if result is None:
            self.previous = None
            return None
        fix, a, b = result
        self.previous = gray.copy(), fix.node, a, b
        return fix

    def _step(self, gray, t, boxes, span):
        if not valid(gray) or not number(t) or t < 0 or not span:
            return None
        if any(isinstance(i, bool) or not isinstance(i, Integral) or
               not 0 <= i < len(self.refs) or self.refs[i] is None for i in span):
            return None
        if self.time is not None and t <= self.time:
            return None
        recent = self.time is not None and t-self.time <= .25
        self.time = t
        mask = self.matcher.world.copy()
        for x,y,r,d,stamp in boxes:
            if not all(map(number, (x,y,r,d,stamp))) or x >= r or y >= d:
                return None
            if 0 <= float(t)-float(stamp) <= .4:
                mask[max(0,int(y)):max(0,math.ceil(d)), max(0,int(x)):max(0,math.ceil(r))] = 0
        if np.count_nonzero((gray >= BLACK) & (mask > 0)) < 1100:
            return None
        if recent and self.previous and self.previous[1] in span and self.age < 4:
            tracked = self.track(gray, mask)
            if tracked:
                self.age += 1
                return tracked
        self.age = 0
        self.matcher.mask = mask
        now = self.matcher.features(gray)
        hits = []
        for node in dict.fromkeys(span):
            pair = self.matcher.pairs(now, self.refs[node], ENOUGH)
            if pair:
                hit = self.geometry(int(node), *pair, mask)
                if hit:
                    hits.append(hit)
        hits.sort(key=lambda hit: hit[0].points, reverse=True)
        if not hits or (len(hits)>1 and hits[1][0].points >= .95*hits[0][0].points):
            return None
        return hits[0]
