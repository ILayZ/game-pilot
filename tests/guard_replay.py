"""python -m tests.guard_replay — одинаковые детекции патрулей на двух политиках."""
from unittest.mock import patch

from tests.encounters import Frame, enemy, replay
from bot.patrol import Patrol


def compare():
    # Интервалы пересечения заданы вручную. Один эпизод на строку.
    cases = [
        ([-26, -16, -8, 0, 10, 20, 30, None, None], {2, 3, 4}),
        ([26, 16, None, 2, -8, -18, None, None, None], {2, 3, 4}),
        ([4, 14, 24, 34, None, None], set()),
        ([32, 32, 32, 32, None, None], set()),
    ]
    for policy in (None, Patrol):
        exposed = unnecessary = wait_ms = 0
        for angles, crossing in cases:
            frames = [Frame(200*i, () if a is None else enemy("guard", a)) for i, a in enumerate(angles)]
            with patch("play.Patrol", return_value=policy() if policy else None):
                ticks = replay(frames)
            exposed += any("w" in ticks[i].keys for i in crossing)
            unnecessary += not crossing and any("guard_wait" in t.events for t in ticks)
            wait_ms += 200 * sum(not t.keys for t in ticks[:-1])
        yield "patrol" if policy else "baseline", exposed, unnecessary, wait_ms


if __name__ == "__main__":
    for row in compare():
        print(*row)
