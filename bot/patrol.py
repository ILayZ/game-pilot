"""Короткий шаг из света патруля. Охранники не входят в список преследователей."""
import cv2
import numpy as np

from .tracking import GAP

PASS = 5.0      # с: после манёвра продолжаем маршрут


class Patrol:
    def __init__(self, timeout=.6):
        self.timeout = timeout
        self.previous = {}
        self.blocked_at = float("-inf")
        self.started = None
        self.backing = False
        self.frames = {}
        self.side = None
        self.close_at = float("-inf")
        self.track = None
        self.pass_until = float("-inf")

    def capture(self, image, at):
        self.frames[at] = cv2.resize(image, (144, 90), interpolation=cv2.INTER_AREA)
        if len(self.frames) > 12:
            del self.frames[next(iter(self.frames))]

    def _side(self, at, enemy):
        # Ищем свет на полу в том же кадре, который видел детектор.
        frame = self.frames.get(at)
        if frame is not None:
            floor = frame[int(90 * max(.55, enemy.box[3] - .03)):83, 36:108, :3]
            low = floor.min(axis=2)
            x = np.nonzero((low > 205) & (floor.max(axis=2) - low < 35))[1]
            if 12 <= len(x) < low.size / 2:
                return "d" if x.mean() < 35.5 else "a"
        return "d" if enemy.angle < 0 else "a"

    def observe(self, rows, at, yaw, turning):
        self.previous = {k: v for k, v in self.previous.items() if at - v[0] <= GAP}
        if turning:
            self.previous.clear()
            return
        for row in rows:
            e = row.enemy
            if (e.name != "guard" or row.id is None or e.sure < .65 or e.height < .2
                    or not e.box or e.box[3] < .55):
                continue
            if e.height >= .4:
                if abs(e.angle) <= 28:
                    self.close_at = at
                    self.previous.clear()
                    return
                continue
            old = self.previous.get(row.id)
            self.previous[row.id] = (at, e.angle + yaw, e.height)
            if not old or at - old[0] < .015:
                continue
            speed = ((e.angle + yaw - old[1] + 180) % 360 - 180) / (at - old[0])
            # Коридор перед камерой плюс половина ширины робота при FOV 90°.
            width = 6 + min(12., (e.box[2] - e.box[0]) * 57)
            future = e.angle + .4 * max(-60., min(60., speed))
            leaving = e.angle * speed > 0 and abs(future) > width and abs(speed) > 5
            if leaving or e.height < .85 * old[2]:
                continue
            if min(e.angle, future) <= width and max(e.angle, future) >= -width:
                self.blocked_at = at
                if self.started is None:
                    self.track = row.id
                    self.side = self._side(at, e)

    def action(self, now, escaping, searching):
        if escaping or searching or now - self.close_at < .6:
            self.previous.clear()
            self.blocked_at = float("-inf")
            active = self.started is not None
            self.started = None
            return "clear" if active else None
        if now < self.pass_until:
            return None
        if now - self.blocked_at > .65:
            active = self.started is not None
            self.started = None
            return "clear" if active else None
        if self.started is None:
            self.backing = False
            self.started = now
            return "step"
        if now - self.started >= self.timeout + .25:
            self.started = None
            self.pass_until = now + PASS
            return "pass"
        if now - self.started >= self.timeout and not self.backing:
            self.backing = True
            return "recover"
        return "hold"
