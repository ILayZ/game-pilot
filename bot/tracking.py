"""Короткие траектории по времени захвата, без экстраполяции пропавших врагов."""
from dataclasses import dataclass
from math import exp, inf

from .enemies import CHASE_SURE, FAR, NEAR, Enemy, rejected


def overlap(a, b):
    if not a or not b:
        return 0.
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])
    common = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return common / max(1e-8, area(a) + area(b) - common)


GAP = .45      # с: вживую между результатами 0,25 с, в каждом четвёртом случае больше 0,3


@dataclass
class Decision:
    id: int
    enemy: Enemy
    angle: float
    height: float
    confidence: float
    ttc: float | None
    accepted: bool
    reason: str


@dataclass
class Track:
    id: int
    at: float
    last: Enemy
    angle: float
    height: float
    confidence: float
    bearing: float = 0.      # направление на врага без учёта поворотов камеры
    speed: float = 0.
    growth: float = 0.
    rising: int = 0
    reliable: bool = False
    strong_at: float = -inf
    previous_strong: float = -inf

    def cost(self, at, e, bearing):
        if self.last.name != e.name:
            return inf
        dt = at - self.at
        error = abs((self.bearing + self.speed * dt - bearing + 180) % 360 - 180)
        ratio = max(e.height, self.last.height) / max(.001, min(e.height, self.last.height))
        if error > min(16, 5 + 90 * dt) or ratio > 2.5:
            return inf
        if e.box and self.last.box:
            if abs(e.box[3] - self.last.box[3]) > .25:
                return inf
        return error + 3 * (1 - overlap(self.last.box, e.box)) + ratio - 1

    def observe(self, at, e, names, turning, bearing, far=FAR):
        dt = at - self.at
        alpha = 1 - exp(-dt / .1)
        self.angle += alpha * (e.angle - self.angle)
        self.height += alpha * (e.height - self.height)
        self.confidence += (1 - exp(-dt / .25)) * (e.sure - self.confidence)     # .25 с: обычный интервал вживую
        clipped = not e.box or min(e.box) <= 0 or max(e.box) >= 1
        usable = not turning and not clipped and e.height < NEAR
        recent = self.reliable and .015 <= dt <= GAP and not turning
        growing = recent and e.height > self.last.height * 1.025
        closing = growing and self.rising >= 1
        self.speed = ((bearing - self.bearing + 180) % 360 - 180) / dt if recent else 0.
        if growing and usable:
            slope = (e.height - self.last.height) / dt
            self.growth = self.growth + alpha * (slope - self.growth) if self.rising else slope
            self.rising += 1
        else:
            self.rising = 0
        # При постоянной скорости и высоте объекта время до контакта примерно h / h'.
        ttc = self.height / self.growth if closing and usable else None
        if usable and e.sure >= CHASE_SURE:
            self.previous_strong, self.strong_at = self.strong_at, at
        gate = rejected(e, names, far)
        relax = (closing and at - self.previous_strong <= 2 * GAP and self.confidence >= CHASE_SURE
                 and e.name in names and e.sure >= .55 and abs(e.angle) <= 43
                 and far < e.height <= .9 and (usable or e.height >= NEAR))
        self.at, self.last, self.reliable, self.bearing = at, e, usable, bearing
        accepted = gate is None or relax
        reason = "strict" if not gate else "approach_" + gate if relax else gate
        return Decision(self.id, e, self.angle, self.height, self.confidence, ttc, accepted, reason)


class Tracker:
    def __init__(self, names, timeout=GAP, far=FAR):
        """far: от врага мельче этой доли высоты кадра не бежим, идём своей дорогой."""
        self.names, self.timeout, self.far = names, timeout, far
        self.tracks = {}
        self.serial, self.latest = 0, -inf

    def update(self, at, enemies, turning=False, yaw=0.):
        """yaw: сколько градусов камера повернулась к этому кадру. turning: резкий поворот, кадр смазан."""
        if at <= self.latest:
            return []
        self.latest = at
        self.tracks = {k: t for k, t in self.tracks.items() if not turning and at - t.at <= self.timeout}
        # Сначала наиболее однозначные пары. У каждой рамки и траектории один партнёр.
        costs = sorted((t.cost(at, e, e.angle + yaw), k, i) for k, t in self.tracks.items()
                       for i, e in enumerate(enemies))
        matched, used = {}, set()
        for cost, k, i in costs:
            if cost < inf and k not in used and i not in matched:
                matched[i] = self.tracks[k]
                used.add(k)
        rows = []
        for i, e in enumerate(enemies):
            track = matched.get(i)
            if track is None:
                self.serial += 1
                track = Track(self.serial, at, e, e.angle, e.height, e.sure, e.angle + yaw)
                self.tracks[self.serial] = track
            rows.append(track.observe(at, e, self.names, turning, e.angle + yaw, self.far))
        return rows

    @staticmethod
    def pick(rows):
        return min((r for r in rows if r.accepted),
                   key=lambda r: (r.ttc if r.ttc is not None else inf, -r.height, -r.confidence),
                   default=None)
