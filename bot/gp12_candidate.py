"""GP-12, вариант C (опыт, к боту не подключён): слежение с проверкой по опорному кадру.

SIFT дорог, поэтому между его вызовами место подтверждается иначе. Движение камеры между
соседними кадрами только предсказывает, где искать точки опорного кадра. Сами точки каждый раз
заново находим от опорного кадра к текущему, поэтому ошибка слежения не накапливается.
Сомнение в любой проверке отдаёт кадр обычному SIFT, а если не узнал и он, ответ None.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .route import BLACK, ENOUGH, FEW, RECOVERY_STRONG, SIZE, Fix, Matcher, quality

BOX_FRESH = 0.4        # с: столько верим рамке врага
GAP = 0.5              # с: после большей паузы слежение не продолжаем
SIFT_FIRST, SIFT_MOST = 0.5, 3.0   # с между плановыми SIFT: сразу после привязки и когда он всякий раз согласен
AGREE_NODE, AGREE_ERROR = 1, 2.0   # узлов и градусов: SIFT согласен со слежением
REST_MOST = 8          # кадров без попыток слежения, если оно срывается раз за разом
SHARP_SHIFT = 60       # точек экрана за кадр: резкий поворот
TRACKS = 160           # столько точек опорного кадра ищем
NEAR = 2               # узлов в обе стороны от последнего сравниваем при слежении
BACK_ERROR = 1.0       # точек экрана: туда и обратно должны вернуться в то же место
ALIKE = 0.75           # сходство окрестностей точки на опорном и текущем кадре
ALIVE, SUPPORT = 0.35, 0.3   # доля видимых точек, найденных на текущем кадре, и доля найденных под общим движением
TURNED = 15            # градусов от опорного кадра: дальше перспектива искажает угол, это работа SIFT
SCALES = 0.7, 1.4      # дальше от опорного кадра слежению не верим
PATCH = 11             # сторона окрестности
LK = dict(winSize=(21, 21), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03))
GRID = np.stack(np.meshgrid(*[np.arange(PATCH, dtype=np.float32) - PATCH // 2] * 2), -1).reshape(-1, 2)


@dataclass(frozen=True)
class Registration:
    """Опорный кадр найден на текущем: fix для бота, move переводит точки опорного кадра в текущий.

    Пары taught и points храним все, не только подошедшие под move: ближние предметы сдвигаются иначе дальних.
    """
    fix: Fix
    move: np.ndarray
    taught: np.ndarray
    points: np.ndarray


@dataclass
class Track:
    """Что помним между кадрами. Нет его, значит место не подтверждено."""
    image: np.ndarray
    found: Registration
    at: float
    sift_at: float
    wait: float              # с до следующего планового SIFT


def _apply(move, points):
    return (points @ move[:, :2].T + move[:, 2]).astype(np.float32)


def _join(outer, inner):
    """Сначала inner, потом outer."""
    return np.vstack([outer, [0, 0, 1]])[:2] @ np.vstack([inner, [0, 0, 1]])


def _patches(gray, points, linear=None):
    grid = GRID if linear is None else GRID @ linear.T.astype(np.float32)
    at = points[:, None] + grid[None]
    got = cv2.remap(gray, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    got -= got.mean(1, keepdims=True)
    return got / np.maximum(np.linalg.norm(got, axis=1, keepdims=True), 1e-3)


class Candidate:
    def __init__(self, anchors, *, fov=90.0, ignore=(), messages=()):
        self.matcher = Matcher(fov, ignore, messages)
        self.anchors = [self._image(a) for a in anchors]
        if any(a is None for a in self.anchors):
            raise ValueError("anchors: нужны серые кадры uint8 360x576")
        self.features = [self.matcher.features(a) for a in self.anchors]
        self.seeds = [self._some(p) for p, _ in self.features]
        self.links = {}
        self.clock, self.track = None, None
        self.rest, self.idle = 1, 0      # срыв слежения стоит времени: после каждого подряд пропускаем вдвое больше кадров
        self.last = "none"       # чем получен последний ответ: flow, sift или none

    @staticmethod
    def _image(gray):
        ok = isinstance(gray, np.ndarray) and gray.dtype == np.uint8 and gray.shape == SIZE[::-1]
        return np.ascontiguousarray(gray) if ok else None

    @staticmethod
    def _some(points):
        """Не больше TRACKS точек, случайных, но всегда одних и тех же: распределены по кадру как у SIFT."""
        points = np.unique(points, axis=0)
        return points[np.sort(np.random.default_rng(0).permutation(len(points))[:TRACKS])]

    def step(self, gray, timestamp_s, enemy_boxes, span):
        """Fix одного из узлов span или None. Плохой вход, как и темнота, забывает слежение."""
        self.last = "none"
        image = self._image(gray)
        try:
            now = float(timestamp_s)
            nodes = sorted({int(i) for i in span if int(i) == i})
            boxes = np.array([[float(v) for v in b] for b in enemy_boxes], np.float64).reshape(-1, 5)
        except (TypeError, ValueError, OverflowError):
            return self._forget()
        if (image is None or not np.isfinite(now) or not np.isfinite(boxes).all() or not nodes
                or nodes[0] < 0 or nodes[-1] >= len(self.anchors) or self.clock is not None and now <= self.clock):
            return self._forget()
        self.clock = now
        if np.percentile(image[self.matcher.world > 0], 99.5) < BLACK:
            return self._forget()
        mask = self._mask(boxes, now)
        track = self.track
        flown, due = None, track and now - track.sift_at >= track.wait
        if track and self.idle:
            self.idle -= 1
        elif track:
            flown = self._follow(image, mask, now, nodes, 0 if due else NEAR)     # для сверки с SIFT хватит прежнего узла
            self.idle, self.rest = (0, 1) if flown else (self.rest - 1, min(REST_MOST, 2 * self.rest))
        if flown and not due:
            self._remember(image, flown, now, track.sift_at, track.wait)
            self.last = "flow"
            return flown.fix
        found = self._sift(image, mask, nodes)
        if not found:
            return self._forget()
        agreed = (flown and abs(flown.fix.node - found.fix.node) <= AGREE_NODE
                  and abs(self._ahead(flown, found)) <= AGREE_ERROR)
        self._remember(image, found, now, now, min(SIFT_MOST, 2 * track.wait) if agreed else SIFT_FIRST)
        self.last = "sift"
        return found.fix

    def _forget(self):
        self.track = None

    def _remember(self, image, found, now, sift_at, wait):
        self.track = Track(image, found, now, sift_at, wait)

    def _ahead(self, a, b):
        """Градусы между двумя ответами в системе одного опорного кадра."""
        if a.fix.node == b.fix.node:
            return a.fix.error - b.fix.error
        link = self._link(a.fix.node, b.fix.node)
        if link is None:
            return np.inf
        centre = np.float32([[SIZE[0] / 2, SIZE[1] / 2]])
        gap = _apply(_join(b.move, link), centre) - _apply(a.move, centre)
        return float(np.degrees(np.arctan(gap[0, 0] / self.matcher.focal)))

    def _mask(self, boxes, now):
        mask = self.matcher.mask
        for x0, y0, x1, y1, seen in boxes:
            if 0 <= now - seen <= BOX_FRESH:
                x0, x1 = np.clip([np.floor(x0), np.ceil(x1)], 0, SIZE[0]).astype(int)
                y0, y1 = np.clip([np.floor(y0), np.ceil(y1)], 0, SIZE[1]).astype(int)
                if x1 > x0 and y1 > y0:
                    mask = mask.copy() if mask is self.matcher.mask else mask
                    mask[y0:y1, x0:x1] = 0
        return mask

    @staticmethod
    def _visible(points, mask):
        edge = PATCH
        x, y = np.round(points).astype(int).T
        ok = (x >= edge) & (x < SIZE[0] - edge) & (y >= edge) & (y < SIZE[1] - edge)
        ok[ok] = mask[y[ok], x[ok]] > 0
        return ok

    # --- Слежение ---

    def _follow(self, image, mask, now, nodes, near):
        """Узнать место без SIFT. None: есть повод для сомнений."""
        track = self.track
        if now - track.at > GAP or track.found.fix.node not in nodes:
            return None
        seen = self._visible(track.found.points, mask)
        if seen.sum() < ENOUGH:
            return None
        taught, before = track.found.taught[seen], track.found.points[seen]
        after, ok, _ = cv2.calcOpticalFlowPyrLK(track.image, image, before[:, None], None, **LK)
        ok = ok.ravel() > 0
        if ok.sum() < max(ENOUGH, ALIVE * len(ok)):
            return None
        taught, before, after = taught[ok], before[ok], after[ok][:, 0]
        if np.linalg.norm(np.median(after - before, axis=0)) > SHARP_SHIFT:
            return None
        move, _ = cv2.estimateAffinePartial2D(taught, after, method=cv2.RANSAC, ransacReprojThreshold=6)
        if move is None:
            return None
        shift = _apply(move, np.float32([[SIZE[0] / 2, SIZE[1] / 2]]))[0, 0] - SIZE[0] / 2
        if abs(np.degrees(np.arctan(shift / self.matcher.focal))) > TURNED:
            return None
        aside = after - _apply(move, taught)
        last, found = track.found.fix.node, []
        for i in nodes:
            if abs(i - last) <= near and (link := self._link(i, last)) is not None:
                got = self._register(i, image, mask, _join(move, link), after, aside)
                if got:
                    found.append(got)
        best = max(found, key=lambda r: quality(r.fix), default=None)
        return best if best and abs(best.fix.error) <= TURNED else None

    def _link(self, a, b):
        """Как точки опорного кадра a ложатся на соседний кадр b. Считаем один раз."""
        if a == b:
            return np.eye(2, 3)
        if (a, b) not in self.links:
            pairs = self.matcher.pairs(self.features[b], self.features[a])
            got = self._geometry(a, *pairs) if pairs else None
            self.links[a, b] = got.move if got and got.fix.points >= ENOUGH else None
        return self.links[a, b]

    def _register(self, i, image, mask, guess, near, aside):
        """Найти точки опорного кадра i на текущем рядом с предсказанным местом и проверить их вид.

        near, aside: известные точки текущего кадра и их отклонения от общего движения."""
        if not SCALES[0] < np.hypot(guess[0, 0], guess[1, 0]) < SCALES[1]:
            return None
        seeds = self.seeds[i]
        if not len(seeds):
            return None
        start = _apply(guess, seeds)
        closest = np.argsort(((start[:, None] - near[None]) ** 2).sum(-1), axis=1)[:, :3]
        start = start + np.median(aside[closest], axis=1).astype(np.float32)
        seen = self._visible(start, mask)
        if seen.sum() < ENOUGH:
            return None
        seeds, start = seeds[seen], start[seen]
        anchor = self.anchors[i]
        points, there, _ = cv2.calcOpticalFlowPyrLK(anchor, image, seeds[:, None], start[:, None].copy(),
                                                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
        back, again, _ = cv2.calcOpticalFlowPyrLK(image, anchor, points, seeds[:, None].copy(),
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
        points = points[:, 0]
        ok = (there.ravel() > 0) & (again.ravel() > 0) & (np.linalg.norm(back[:, 0] - seeds, axis=1) < BACK_ERROR)
        ok[ok] = self._visible(points[ok], mask)
        if ok.sum() < ENOUGH:
            return None
        alike = (_patches(self.anchors[i], seeds[ok]) * _patches(image, points[ok], guess[:, :2])).sum(1)
        ok[ok] = alike > ALIKE
        if ok.sum() < max(ENOUGH, ALIVE * len(seeds)):
            return None
        got = self._geometry(i, seeds[ok], points[ok])
        return got if got and got.fix.points >= max(ENOUGH, SUPPORT * ok.sum()) else None

    # --- SIFT ---

    def _sift(self, image, mask, nodes):
        """Обычное узнавание, но враги закрыты, а слабое совпадение проверяем ещё и по виду."""
        clear = self.matcher.clahe.apply(image)
        points, descriptors = self.matcher.sift.detectAndCompute(clear, mask)
        if len(points) < FEW:
            points, descriptors = self.matcher.keen.detectAndCompute(clear, mask)
        here = np.float32([p.pt for p in points]).reshape(-1, 2), descriptors
        found = []
        for i in nodes:
            pairs = self.matcher.pairs(here, self.features[i])
            got = self._geometry(i, *pairs) if pairs else None
            if got and got.fix.points >= ENOUGH:
                found.append(got)
        for got in sorted(found, key=lambda r: quality(r.fix), reverse=True):
            if got.fix.points >= RECOVERY_STRONG or self._register(
                    got.fix.node, image, mask, got.move, got.points, got.points - _apply(got.move, got.taught)):
                return got
        return None

    def _geometry(self, i, a, b):
        """Те же правила, что в Matcher.compare, но с самим преобразованием."""
        focal, middle = self.matcher.focal, SIZE[0] / 2
        move, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=6)
        if move is None:
            return None
        good, scale = inliers.ravel() > 0, float(np.hypot(move[0, 0], move[1, 0]))
        if good.sum() < 8 or not 0.4 < scale < 2.5 or abs(move[1, 0]) > 0.25 * scale:
            return None
        ax, bx = (np.degrees(np.arctan((v[good, 0] - middle) / focal)) for v in (a, b))
        return Registration(Fix(i, int(good.sum()), float(np.median(bx - ax)), scale), move, a, b)
