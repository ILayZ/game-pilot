"""Проверка бота на записях, без ввода в игру.

    python offline.py check                          # размеченные кадры из labels.csv
    python offline.py replay 1 686 790               # запись 1, секунды 686-790: что решил бы бот
Ответы Gemini сохраняются в results/ и повторно не запрашиваются. --name задаёт имя новой серии.
"""
import argparse, csv, json, os, statistics, time
from pathlib import Path

import numpy as np
from PIL import Image

from bot.policy import decide
from bot.profile import load
from bot.reflex import ReflexObserver
from bot.state import BotState, Scene
from bot.strategist import look, parse

HERE = Path(__file__).parent
FNAF = load("fnaf")                # записи и разметка есть только для неё
RECORDINGS = Path(os.environ.get("GAME_RECORDINGS", HERE / "recordings"))   # recording1/f00001.jpg, ...
GAME_AREA = (1, 38, 1153, 758)   # окно 1154x759 без заголовка и рамки
INTERVAL = 4.0                   # с: бесплатный лимит 15 запросов в минуту


def frame_path(recording, second):
    """Последний кадр не позже second: запись пропускает секунды, когда картинка не менялась."""
    folder = RECORDINGS / f"recording{recording}"
    return next(p for s in range(second, -1, -1) if (p := folder / f"f{s:05}.jpg").exists())


def ask_all(frames, out):
    """[(запись, секунда)] -> {(запись, секунда): строка результата}. Удачные ответы берутся из out."""
    rows = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            rows[row["recording"], row["second"]] = row
    last = -INTERVAL
    for recording, second in frames:
        if (row := rows.get((recording, second))) and not row["error"]:
            continue
        time.sleep(max(0, last + INTERVAL - time.monotonic()))
        last = time.monotonic()
        path = frame_path(recording, second)
        result = look(Image.open(path).crop(GAME_AREA), second, FNAF.prompt)
        row = {"recording": recording, "second": second, "frame": path.name,
               "seconds": round(result.seconds, 2), "raw": result.raw, "error": result.error}
        rows[recording, second] = row
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(recording, second, row["seconds"], result.error or " ".join(result.raw.split()), flush=True)
    return rows


def check(name):
    with (HERE / "labels.csv").open(encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    rows = ask_all([(int(l["recording"]), int(l["second"])) for l in labels], HERE / "results" / f"{name}.jsonl")
    score = {}

    def count(what, ok, label, view):
        good, total = score.get(what, (0, 0))
        score[what] = good + ok, total + 1
        if not ok:
            print(f"ОШИБКА {what}: {label['recording']}:{label['second']} ({label['note']}) ответ {view}")

    print()
    times = []
    for label in labels:
        row = rows[int(label["recording"]), int(label["second"])]
        count("ответ получен", not row["error"], label, row["error"])
        if row["error"]:
            continue
        times.append(row["seconds"])
        view = parse(row["raw"], 0)
        count("сцена", view.scene.value == label["scene"], label, view.scene.value)
        if label["scene"] != "play":
            continue
        if label["threat"] == "none":
            count("нет ложной тревоги", view.threat is None, label, view.threat)
            continue
        count("враг замечен", view.threat is not None, label, view.scene.value)
        if view.threat:
            count("сторона", view.threat.side.value in label["threat"].split("|"), label, view.threat.side.value)
            if label["near"]:
                count("близко/далеко", view.threat.near == (label["near"] == "yes"), label, view.threat.near)
    print()
    for what, (good, total) in score.items():
        print(f"{what}: {good}/{total}")
    print(f"медиана {statistics.median(times):.2f} с, максимум {max(times):.2f} с")


def replay(recording, start, end, name):
    """Кадр снимается каждые 4 с, ответ приходит с измеренной задержкой, решение каждую секунду.

    Записи около 1 кадра в секунду и игрой управлял человек: застревание здесь не проверяется,
    а решения бота на ход событий не влияют.
    """
    seconds = list(range(start, end + 1, int(INTERVAL)))
    rows = ask_all([(recording, s) for s in seconds], HERE / "results" / f"{name}.jsonl")
    state, waiting, previous, observer = BotState(), [], None, ReflexObserver(FNAF)
    for s in seconds:
        row = rows[recording, s]
        waiting.append((s + row["seconds"], None if row["error"] else parse(row["raw"], s)))
    print()
    for now in range(start, end + 1):
        while waiting and waiting[0][0] <= now:
            _, view = waiting.pop(0)
            if view:
                state = state.see(view)
                seen = view.scene.value
                if view.scene in (Scene.PLAY, Scene.HIDING):
                    t = view.threat
                    seen += f" угроза {t.side.value} {'близко' if t.near else 'далеко'}" if t else " чисто"
                    seen += f", проход {view.open_side.value if view.open_side else 'нет'}"
                if view.objective:
                    seen += f", задание: {view.objective}"
                if view.tab:
                    seen += f", вкладка {view.tab}"
                print(f"{now:5}   кадр {view.taken_at}: {seen}")
            else:
                print(f"{now:5}   ответа нет")
        image = np.asarray(Image.open(frame_path(recording, now)).convert("RGB").crop(GAME_AREA))[..., ::-1]
        state = state.sense(observer.observe(image, now, walking=False))
        action = decide(state, now)
        if previous is None or (action.do, action.turn) != (previous.do, previous.turn):
            print(f"{now:5} > {action.do.value} {action.turn.value if action.turn.value != 'none' else ''}")
            previous = action


def main():
    a = argparse.ArgumentParser()
    a.add_argument("command", choices=["check", "replay"])
    a.add_argument("range", type=int, nargs="*", help="для replay: запись, первая и последняя секунда")
    a.add_argument("--name", help="имя файла в results/ без расширения")
    a = a.parse_args()
    if a.command == "check":
        check(a.name or "strategist_check")
    elif len(a.range) == 3:
        replay(*a.range, a.name or "replay")
    else:
        raise SystemExit("replay: нужны запись, первая и последняя секунда")


if __name__ == "__main__":
    main()
