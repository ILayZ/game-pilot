"""python -m tests.tracking_replay — одинаковые детекции, старый фильтр и трекер."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from bot.enemies import chaser, rejected
from tests.encounters import CASES, Frame, enemy, replay, report


class SingleFrame:
    def __init__(self, names):
        self.names = names

    def update(self, at, enemies, turning=False, yaw=0.):
        chosen = chaser(enemies, self.names)
        return [SimpleNamespace(enemy=e, accepted=e is chosen, angle=e.angle, id=None, ttc=None,
                                reason=rejected(e, self.names) or "strict") for e in enemies]

    def pick(self, rows):
        return next((r for r in rows if r.accepted), None)


def sequences():
    # Конец положительного эпизода — условный момент поимки через 500 мс.
    yield "ordinary", CASES["chica"], 500
    for name, angle, score in [("dip", 0, .60), ("edge", 40, .9)]:
        frames = [Frame(0, enemy(angle=angle, height=.08)), Frame(90, enemy(angle=angle, height=.11)),
                  Frame(220, (replace(enemy(angle=angle, height=.17)[0], sure=score),), "escape"),
                  Frame(380, enemy(angle=angle, height=.28) if not angle else (), "escape")]
        yield name, frames, 500
    for name, angle, score, heights in [
            ("weak edge", 40, .60, [.15, .20, .28]),
            ("stationary edge", 40, .90, [.2, .2, .2]),
            ("receding edge", 40, .90, [.3, .2, .15])]:
        yield name, [Frame(ms, (replace(enemy(angle=angle, height=h)[0], sure=score),))
                     for ms, h in zip([0, 110, 270], heights)], 500
    yield "guard", CASES["guard"], 500


def compare_filters():
    result = {}
    for mode in ("single", "tracking"):
        leads, missed, false, duration = {}, 0, 0, 0
        for name, frames, end in sequences():
            if mode == "single":
                with patch("play.Tracker", SingleFrame):
                    trace = replay(frames)
            else:
                trace = replay(frames)
            stats = report(frames, trace)
            if any(f.mode == "escape" for f in frames):
                leads[name] = end - stats.accepted if stats.accepted is not None else None
            missed += stats.missed
            false += stats.false_escapes
            duration += end
        result[mode] = dict(lead_ms=leads, missed=missed, false_per_minute=false * 60000 / duration)
    return result


if __name__ == "__main__":
    for mode, metrics in compare_filters().items():
        print(mode, metrics)
