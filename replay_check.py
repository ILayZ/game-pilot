"""Проверка на записанных кадрах, без игры: узнаёт ли бот дорогу не хуже, чем раньше.

    python replay_check.py ../game-pilot-recordings            # сравнить с replay_baseline.json
    python replay_check.py ../game-pilot-recordings --update   # записать новую точку отсчёта
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

BASELINE = Path(__file__).with_name("replay_baseline.json")
NEAR = 5          # узлов: дальше от журнала место считаем неверным
MISSES = 5        # кадров подряд без места: слежение потеряно, ставим его по журналу
MOVED = 0.5       # узла: меньше этого бот стоял, кадр повторяет прошлый
SLACK = 0.02      # доля кадров: такое ухудшение ещё не ошибка
SLACK_LOST = 1    # потерь слежения на попытку


def track(rows, locate):
    """rows: [{frame, place, points}]; locate(кадр, место) -> узел или None.

    Каждый кадр ищем вокруг СВОЕГО прошлого ответа. Журнал нужен для начала, сверки и возврата после потери.
    В счёт не идут кадры, где и сам бот в игре места не знал (points пустые) или стоял на месте."""
    place, misses, last = None, 0, None
    result = dict(frames=0, right=0, wrong=0, missed=0, lost=0)
    for row in rows:
        if not row["points"] or last is not None and abs(row["place"] - last) < MOVED:
            continue
        last = row["place"]
        if place is None:
            place = row["place"]
        node = locate(row["frame"], place)
        good = node is not None and abs(node - row["place"]) <= NEAR
        result["frames"] += 1
        result["right" if good else "missed" if node is None else "wrong"] += 1
        if node is not None:
            place = node
        misses = 0 if good else misses + 1
        if misses == MISSES:
            result["lost"] += 1
            place, misses = None, 0
    return result


def worse(now, before):
    """Чем now хуже before: список строк, пустой, если не хуже."""
    problems = [f"{name}: записи нет" for name in before if name not in now]
    problems += [f"{name}: нет точки отсчёта, нужен --update" for name in now if name not in before]
    for name in sorted(now.keys() & before.keys()):
        a, b = now[name], before[name]
        if a["frames"] != b["frames"]:
            problems.append(f"{name}: кадров {a['frames']}, было {b['frames']}")
            continue
        slack = max(1, SLACK * b["frames"])
        if a["right"] < b["right"] - slack:
            problems.append(f"{name}: верных мест {a['right']}, было {b['right']}")
        if a["wrong"] > b["wrong"] + slack:
            problems.append(f"{name}: неверных мест {a['wrong']}, было {b['wrong']}")
        if a["lost"] > b["lost"] + SLACK_LOST:
            problems.append(f"{name}: потерь слежения {a['lost']}, было {b['lost']}")
    return problems


_route = _matcher = None


def _start():
    global _matcher
    from bot.profile import load
    from bot.route import Matcher
    cv2.setNumThreads(1)                              # процессов уже столько, сколько ядер
    profile = load("fnaf")
    _matcher = Matcher(profile.fov, profile.overlay, profile.messages, profile.hint, profile.hide)
    _matcher.bearing = lambda *a: None                # сторона узла для узнавания места не нужна


def _features(path):
    return _matcher.features(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE))


def _open_route(folder):
    global _route
    from bot.route import Route
    _start()
    _route = Route(folder, _matcher)


def _attempt(folder):
    from bot.route import small
    folder = Path(folder)

    def locate(frame, place):
        image = cv2.imdecode(np.fromfile(folder / frame, np.uint8), cv2.IMREAD_COLOR)
        fix = _route.locate(small(image), place)
        return fix and fix.node

    rows = [json.loads(line) for line in (folder / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    return folder.name, track(rows, locate)


def measure(data, workers):
    from bot.route import Route
    data = Path(data)
    route, attempts = data / "routes" / "b2", sorted(p for p in (data / "attempts").iterdir() if p.is_dir())
    cache = route / "cache.npz"
    cache.unlink(missing_ok=True)                     # приметы считаем кодом этой ветки, а не берём готовые
    try:
        nodes = [route / f"{i:04d}.jpg" for i in range(len(json.loads((route / "route.json").read_bytes())))]
        with ProcessPoolExecutor(workers, initializer=_start) as pool:
            ready = pool.map(_features, nodes, chunksize=8)
            _start()
            _matcher.features = lambda image: next(ready)      # Route просит их по порядку узлов
            Route(route, _matcher)                             # и кладёт в cache.npz для процессов ниже
        print("маршрут готов", flush=True)
        attempts.sort(key=lambda p: -(p / "log.jsonl").stat().st_size)
        with ProcessPoolExecutor(workers, initializer=_open_route, initargs=(route,)) as pool:
            return dict(sorted(pool.map(_attempt, map(str, attempts))))
    finally:
        cache.unlink(missing_ok=True)                 # без сторон узлов он для игры не годится


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--update", action="store_true")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    a = p.parse_args()
    began = time.monotonic()
    now = measure(a.data, a.workers)
    before = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    print(f"{'попытка':17} кадров  верно  неверно  не узнал  потерь   (в скобках было)")
    for name, r in now.items():
        b = before.get(name, {})
        print(f"{name:17} {r['frames']:6}  " + "  ".join(f"{r[k]:4} ({b.get(k, '-')})" for k in ("right", "wrong", "missed", "lost")))
    print(f"{time.monotonic() - began:.0f} с")
    if a.update:
        BASELINE.write_text(json.dumps(now, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("Точка отсчёта записана")
        return 0
    problems = worse(now, before)
    print("\n".join(["Стало хуже:", *problems]) if problems else "Не хуже точки отсчёта")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
