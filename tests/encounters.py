"""Синтетические встречи. Запуск из корня: python -m tests.encounters"""
from dataclasses import dataclass, replace
from itertools import zip_longest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import play
from bot.enemies import Enemy
from bot.game import Hands
from bot.profile import load
from bot.route import Fix, Node
from tests.test_game import Fake


@dataclass(frozen=True)
class Frame:
    ms: int
    enemies: tuple = ()
    mode: str = "walk"   # эталон, не передаётся боту
    keys: str = "w"
    age: int = 0
    outage: bool = False
    focused: bool = True


@dataclass(frozen=True)
class Tick:
    ms: int
    mode: str
    keys: str
    dx: int
    events: tuple


@dataclass(frozen=True)
class Report:
    detected: int | None
    accepted: int | None
    moved: int | None
    missed: int
    false_escapes: int


def enemy(name="chica", angle=0, height=.35):
    x = .5 + .5 * np.tan(np.radians(angle))
    return (Enemy(name, .9, angle, height, (x-.04, .8-height, x+.04, .8)),)


CASES = {
    "chica": [Frame(0, enemy(height=.08)), Frame(100, enemy(height=.11)),
              Frame(200, enemy(height=.25), "escape", "s")],
    "monty": [Frame(0, enemy("monty", 42)), Frame(50, enemy("monty", 25), "escape", "as"),
              Frame(100, enemy("monty", 12), "escape", "as")],
    "guard": [Frame(0, enemy("guard")), Frame(50, enemy("guard", -10))],
    # Более свежего результата до них нет: отклонить можно только по возрасту.
    "stale": [Frame(0, enemy(), age=650), Frame(50, enemy(), age=700)],
    "late": [Frame(0, enemy(), "escape", "s", age=500)],
    "occlusion": [Frame(0, enemy(), "escape", "s"), Frame(50, (), "escape", "s"),
                  Frame(100, enemy(), "escape", "s")],
    "outage": [Frame(0), Frame(50, outage=True), Frame(100, enemy())],
    "focus": [Frame(0, enemy(), "escape", "s"), Frame(50, mode="stop", keys="", focused=False)],
}


class DetectorFeed:
    error = None

    def show(self, image, now):
        pass  # Готовые результаты задаёт сценарий.

    def close(self):
        return True


def replay(frames, patrol=None):
    image = np.full((720, 1152, 3), 80, np.uint8)
    window = SimpleNamespace(grab=lambda: image, front=True)
    window.focused = lambda: window.front
    sink = Fake()
    hands = Hands(sink, window.focused, 10.75)
    route = SimpleNamespace(nodes=[Node(frozenset({"w"}), 0) for _ in range(50)],
                            now=(None, True), drift=lambda _: None,
                            matcher=SimpleNamespace(pairs=lambda *_: None),
                            locate=lambda *_: Fix(0, 40, 0, 1))
    events, trace = [], []
    profile = replace(load("fnaf"), enemies_model=None)
    session = play.Session(profile, window, hands, lambda event, **kw: events.append(event),
                           route=route, offline=True)
    session.patrol = patrol
    session.eyes = feed = DetectorFeed()
    down = set()
    try:
        # Меняем только часы модуля play. Время кадра и выдачи результата различаются.
        with patch.object(play, "time") as clock:
            for frame in frames:
                if (trace and frame.ms <= trace[-1].ms) or frame.age < 0:
                    raise ValueError("invalid encounter time")
                now = 10 + frame.ms / 1000
                clock.monotonic.return_value = now
                window.front = frame.focused
                feed.seen = (now - frame.age / 1000, frame.enemies)
                feed.error = "offline" if frame.outage else None
                events.clear()
                sink.sent.clear()
                if session.eyes is feed and frame.focused and frame.enemies and not feed.error:
                    events.append("detection")
                active = session.step()
                dx = 0
                for event in sink.sent:
                    if isinstance(event, tuple):
                        key, pressed = event
                        (down.add if pressed else down.discard)(key)
                    else:
                        dx += event
                mode = "stop" if not active else "escape" if session.follower.fleeing else "walk"
                trace.append(Tick(frame.ms, mode, "".join(sorted(down)), dx, tuple(events)))
                if not active:
                    break
    finally:
        session.close()
    return trace


def compare(expected, actual):
    for i, (left, right) in enumerate(zip_longest(expected, actual)):
        if left != right:
            raise AssertionError(f"tick {i}: {left!r} != {right!r}")


def report(frames, trace):
    # Один эпизод угрозы на сценарий. Считаем начало побега один раз.
    detected = next((t.ms for t in trace if "detection" in t.events), None)
    accepted = next((t.ms for t in trace if "flee" in t.events), None)
    moves = [t.ms for t in trace if t.mode == "escape" and set(t.keys) & set("wasd")]
    expected = {f.ms for f in frames if f.mode == "escape"}
    missed = int(bool(expected) and expected.isdisjoint(moves))
    false = sum("flee" in t.events and t.ms not in expected for t in trace)
    return Report(detected, accepted, moves[0] if moves else None, missed, false)


if __name__ == "__main__":
    for name, frames in CASES.items():
        print(name, report(frames, replay(frames)))
