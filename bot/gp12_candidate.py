"""GP-12 three-way pilot, arm A: stateless masked SIFT (no live controls).

Deliberately independent of Follower. This is a conservative control arm,
not the full optical-flow solution. All observations must be geometrically
confirmed on the current frame; no extrapolation of node progress.
"""
import math
from numbers import Integral, Real

import cv2
import numpy as np

from .route import BLACK, ENOUGH, Fix, SIZE, quality


class Candidate:
    MAX_AGE = 0.4
    PAD = 8
    MIN_COVERAGE = 0.20
    # Match density and spatial support checks add conservative abstention.
    MIN_INLIER_FRACTION = 0.55
    MIN_HULL_FRACTION = 0.025
    AMBIGUITY_RATIO = 1.10

    def __init__(self, anchors, *, fov=90.0, ignore=(), messages=()):
        if not isinstance(fov, Real) or not math.isfinite(fov) or not 0 < fov < 180:
            raise ValueError("invalid fov")
        self.focal = SIZE[0] / (2 * math.tan(math.radians(fov / 2)))
        self.mask = np.full(SIZE[::-1], 255, np.uint8)
        for rect in (*ignore, *messages):
            if (len(rect) != 4 or not all(isinstance(v, Real) and math.isfinite(v) for v in rect)
                    or not 0 <= rect[0] < rect[2] <= 1 or not 0 <= rect[1] < rect[3] <= 1):
                raise ValueError("invalid UI mask")
            x0,y0,x1,y1 = rect
            self.mask[int(y0*SIZE[1]):math.ceil(y1*SIZE[1]),
                      int(x0*SIZE[0]):math.ceil(x1*SIZE[0])] = 0
        self.sift = cv2.SIFT_create(500, contrastThreshold=0.015)
        self.clahe = cv2.createCLAHE(3.0, (8, 8))
        self.match = cv2.BFMatcher(cv2.NORM_L2)
        self.anchors = []
        for image in anchors:
            if not self._valid_frame(image):
                raise ValueError("invalid anchor")
            self.anchors.append(self._features(image, self.mask))
        if not self.anchors:
            raise ValueError("empty anchors")
        self._last_time = None

    @staticmethod
    def _valid_frame(gray):
        return isinstance(gray, np.ndarray) and gray.shape == SIZE[::-1] and gray.dtype == np.uint8

    def _features(self, gray, mask):
        eligible = gray[mask > 0]
        if (eligible.size < gray.size * self.MIN_COVERAGE
                or np.percentile(eligible, 99.5) < BLACK or np.std(eligible) < 3.):
            return np.empty((0,2),np.float32), None
        image = self.clahe.apply(gray)
        # Descriptor support can cross a masked edge even when a keypoint
        # centre is outside it. Reject according to point scale and distance.
        points, desc = self.sift.detectAndCompute(image, mask)
        if not points or desc is None:
            return np.empty((0,2),np.float32), None
        if np.any(mask == 0):
            distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            keep = [i for i,p in enumerate(points)
                    if distance[min(SIZE[1]-1,max(0,int(p.pt[1]))),
                                min(SIZE[0]-1,max(0,int(p.pt[0])))] > max(3., 3.*p.size)]
            points = [points[i] for i in keep]
            desc = desc[keep]
        if len(points) < ENOUGH:
            return np.empty((0,2),np.float32), None
        return np.float32([p.pt for p in points]).reshape(-1,2), desc

    def _frame_mask(self, timestamp_s, boxes):
        mask = self.mask.copy()
        for box in boxes:
            if len(box) != 5 or not all(isinstance(v,Real) and math.isfinite(v) for v in box):
                raise ValueError("invalid enemy box")
            x0,y0,x1,y1,seen = box
            if x0 >= x1 or y0 >= y1:
                raise ValueError("invalid enemy box")
            if not 0 <= timestamp_s-seen <= self.MAX_AGE:
                continue
            # Integer-exclusive bounding boxes, clamped to the image.
            x0 = max(0, min(SIZE[0], math.floor(x0)-self.PAD))
            x1 = max(0, min(SIZE[0], math.ceil(x1)+self.PAD))
            y0 = max(0, min(SIZE[1], math.floor(y0)-self.PAD))
            y1 = max(0, min(SIZE[1], math.ceil(y1)+self.PAD))
            mask[y0:y1,x0:x1] = 0
        return mask

    def _compare(self, now, anchor):
        p,d=now
        q,e=anchor
        if d is None or e is None or min(len(p),len(q))<ENOUGH:
            return None
        # Mutual ratio matches: one-to-one feature correspondence.
        forward={ms[0].queryIdx:ms[0].trainIdx for ms in self.match.knnMatch(e,d,k=2)
                 if len(ms)==2 and ms[0].distance<.75*ms[1].distance}
        backward={ms[0].queryIdx:ms[0].trainIdx for ms in self.match.knnMatch(d,e,k=2)
                  if len(ms)==2 and ms[0].distance<.75*ms[1].distance}
        pairs=[(i,j) for i,j in forward.items() if backward.get(j)==i]
        if len(pairs)<ENOUGH:
            return None
        a,b=q[[i for i,j in pairs]],p[[j for i,j in pairs]]
        moved,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=4)
        if moved is None or inliers is None or not np.isfinite(moved).all():
            return None
        good=inliers.ravel().astype(bool)
        n=int(good.sum())
        scale=float(np.hypot(moved[0,0],moved[1,0]))
        if (n<ENOUGH or n/len(pairs)<self.MIN_INLIER_FRACTION or not .4<scale<2.5
                or abs(moved[1,0])>.25*scale):
            return None
        # Local texture (e.g. one sign or enemy fragment) cannot establish place.
        for points in (a[good],b[good]):
            if cv2.contourArea(cv2.convexHull(points)) < self.MIN_HULL_FRACTION*SIZE[0]*SIZE[1]:
                return None
        ax,bx=(np.degrees(np.arctan((v[:,0]-SIZE[0]/2)/self.focal)) for v in (a,b))
        error=float(np.median(bx[good]-ax[good]))
        if not math.isfinite(error):
            return None
        return n,error,scale

    def step(self, gray, timestamp_s, enemy_boxes, span):
        if (not self._valid_frame(gray) or not isinstance(timestamp_s,Real)
                or not math.isfinite(timestamp_s)
                or self._last_time is not None and timestamp_s < self._last_time):
            return None
        try:
            indices=tuple(span)
            if (not indices or any(not isinstance(i, Integral) or isinstance(i, (bool,np.bool_))
                                   or not 0<=i<len(self.anchors) for i in indices)):
                return None
            mask=self._frame_mask(timestamp_s,enemy_boxes)
        except (ValueError,TypeError,OverflowError):
            return None
        self._last_time=timestamp_s
        try:
            now=self._features(gray,mask)
            fixes=[]
            for i in sorted(set(indices)):
                result=self._compare(now,self.anchors[i])
                if result is not None:
                    fixes.append(Fix(int(i),*result))
        except cv2.error:
            return None
        if not fixes:
            return None
        fixes.sort(key=quality,reverse=True)
        if len(fixes)>1 and quality(fixes[0]) <= self.AMBIGUITY_RATIO*quality(fixes[1]):
            return None
        return fixes[0]
