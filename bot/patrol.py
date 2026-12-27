"""Ожидание патруля на пути. Охранники не входят в список преследователей."""
from .tracking import GAP

PASS = 5.0      # с: не дождались, идём мимо и этого охранника больше не ждём


class Patrol:
    def __init__(self, timeout=3.0):
        self.timeout = timeout
        self.previous = {}
        self.blocked_at = float("-inf")
        self.waiting = None
        self.retried = False
        self.track = None
        self.pass_until = float("-inf")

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
                self.blocked_at, self.track = at, row.id

    def action(self, now, escaping, searching):
        if escaping:
            self.previous.clear()
            self.blocked_at = float("-inf")
        if now < self.pass_until:
            return None
        if now - self.blocked_at > .65:
            clear = self.waiting is not None
            self.waiting, self.retried = None, False
            return "clear" if clear else None
        if searching:
            return None
        if self.retried:
            self.waiting, self.retried, self.pass_until = None, False, now + PASS
            return "pass"
        if self.waiting is None:
            self.waiting = now
            return "wait"
        if now - self.waiting >= self.timeout:
            self.retried = True
            return "recover"
        return "hold"
