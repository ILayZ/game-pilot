"""Проверка на записанных кадрах, без игры: замечает ли детектор Чику и Монти не хуже, чем раньше.

    python detect_check.py ../game-pilot-recordings                 # сравнить с detect_baseline.json
    python detect_check.py ../game-pilot-recordings --model x.onnx  # то же для другой сети
    python detect_check.py ../game-pilot-recordings --update        # записать новую точку отсчёта
"""
import argparse, json, sys
from pathlib import Path

BASELINE = Path(__file__).with_name("detect_baseline.json")
OVERLAP = 0.4     # рамка сети и размеченная: это один и тот же враг
SLACK = 1         # на столько кадров может отличаться другой компьютер


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def score(frames, near):
    """frames: [(размеченные [(имя, рамка)], найденные [(имя, рамка)])] -> счёт.

    far: враг ещё ниже near по высоте рамки, бежать не поздно. close: уже вплотную.
    false: рамка там, где этого врага нет."""
    result = {"false": 0}
    for truth, found in frames:
        left = list(found)
        for name, box in truth:
            cell = result.setdefault(f"{name} {'far' if box[3] - box[1] < near else 'close'}", dict(seen=0, all=0))
            cell["all"] += 1
            best = max((f for f in left if f[0] == name), key=lambda f: iou(f[1], box), default=None)
            if best and iou(best[1], box) >= OVERLAP:
                cell["seen"] += 1
                left.remove(best)
        result["false"] += len(left)
    return dict(sorted(result.items()))


def worse(now, before):
    """Чем now хуже before: список строк, пустой, если не хуже."""
    if now.keys() != before.keys():
        return ["набор кадров другой, нужен --update"]
    problems = []
    for key, b in before.items():
        a = now[key]
        if key == "false":
            if a > b + SLACK:
                problems.append(f"ложных рамок {a}, было {b}")
        elif a["all"] != b["all"]:
            problems.append(f"{key}: размечено {a['all']}, было {b['all']}")
        elif a["seen"] < b["seen"] - SLACK:
            problems.append(f"{key}: замечено {a['seen']}, было {b['seen']}")
    return problems


def measure(data, model):
    import cv2
    from bot.enemies import CHASE_SURE, NEAR, Detector
    from bot.profile import load
    profile = load("fnaf")
    detector = Detector(model, profile.enemies, profile.fov)
    frames = []
    for name, label in json.loads((data / "labels.json").read_text(encoding="utf-8")).items():
        image = cv2.imread(str(data / "frames" / name))
        if image is None:
            raise SystemExit(f"Нет кадра {name}")
        found = [(e.name, e.box) for e in detector.look(image) if e.sure >= CHASE_SURE and e.name in profile.chasers]
        frames.append(([(n, box) for n, *box in label["enemies"]], found))
    return score(frames, NEAR)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--model")
    p.add_argument("--update", action="store_true")
    a = p.parse_args()
    data = Path(a.data) / "detector"
    now = measure(data, a.model or data / "fnaf_enemies.onnx")
    before = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    for key, cell in now.items():
        old = before.get(key)
        if key == "false":
            print(f"ложных рамок {cell} (было {'-' if old is None else old})")
        else:
            print(f"{key}: замечено {cell['seen']} из {cell['all']} (было {old['seen'] if old else '-'})")
    if a.update:
        BASELINE.write_text(json.dumps(now, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("Точка отсчёта записана")
        return 0
    problems = worse(now, before)
    print("\n".join(["Стало хуже:", *problems]) if problems else "Не хуже точки отсчёта")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
