"""python -m tests.benchmark_latency — проверка конвейера без окна и весов."""
import json
import time

from bot.enemies import Watcher
from bot.latency import Cadence, Profile
from play import TICK
from tests.benchmark_recorder import session_for
from tests.encounters import enemy


class Synthetic:
    def __init__(self):
        self.began = time.monotonic()

    def look(self, image):
        time.sleep(.020)
        return enemy() if 1 < time.monotonic() - self.began < 1.5 else enemy("guard", 32)


def run(hz):
    session = session_for(None)
    session.cadence = Cadence(hz)
    session.eyes = Watcher(Synthetic())
    stats = session.profile_loop = session.eyes.profile = Profile(hz, warmup=.5)
    try:
        for i in range(70):
            start = time.monotonic()
            if not session.step():
                raise RuntimeError(session.finished)
            elapsed = time.monotonic() - start
            stats.add("tick", elapsed)
            time.sleep(max(.005, TICK - elapsed))
    finally:
        session.close()
    return stats.report()


if __name__ == "__main__":
    print(json.dumps([run(hz) for hz in (5, 10, 15)], indent=2))
