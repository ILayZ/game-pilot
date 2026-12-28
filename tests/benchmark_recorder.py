"""python -m tests.benchmark_recorder — offline synthetic Session.step, no device I/O."""
from dataclasses import replace
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import play
from bot.game import Hands, NoInput
from bot.profile import load
from bot.recorder import Recorder, RecordedInput
from bot.route import Fix, Node
from tests.encounters import DetectorFeed, enemy


def session_for(rec):
    image = np.full((720, 1152, 3), 80, np.uint8)
    window = SimpleNamespace(grab=lambda: image, focused=lambda: True)
    backend = RecordedInput(NoInput(), rec, False) if rec else NoInput()
    hands = Hands(backend, window.focused, 10.75)
    route = SimpleNamespace(nodes=[Node(frozenset({"w"}), 0) for _ in range(50)],
                            now=(None, True), drift=lambda _: None,
                            matcher=SimpleNamespace(pairs=lambda *_: None),
                            locate=lambda *_: Fix(0, 40, np.float32(0), 1))
    session = play.Session(replace(load("fnaf"), enemies_model=None), window, hands,
                           lambda *a, **kw: None, route=route, offline=True, recorder=rec)
    session.eyes = feed = DetectorFeed()
    feed.show = lambda image, t: setattr(feed, "seen", (t, enemy("guard", 32)))
    return session


def run(enabled):
    samples = []
    with TemporaryDirectory() as folder, patch.object(play, "time") as clock:
        rec = Recorder(folder, clock=lambda: clock.monotonic.return_value) if enabled else None
        try:
            session = session_for(rec)
            for i in range(440):
                clock.monotonic.return_value = 100 + i * play.TICK
                start = perf_counter_ns()
                ok = session.step()
                elapsed = (perf_counter_ns() - start) / 1e6
                if not ok:
                    raise RuntimeError(session.finished)
                if i >= 40:
                    samples.append(elapsed)
            session.close()
        finally:
            if rec:
                rec.close()
    return np.percentile(samples, 95)


if __name__ == "__main__":
    off, on = run(False), run(True)
    print(f"p95 ms   off {off:.3f}   on {on:.3f}   delta {on-off:+.3f}")
