"""Готова ли машина к прогонам. Запускать перед серией: игра снята с паузы, персонаж стоит на старте маршрута.
Без --control ничего не нажимает, даже чтобы вывести окно вперёд: переключитесь на игру сами.

    python preflight.py --route routes/dj_b3             # только смотрит, ввода нет
    python preflight.py --route routes/dj_b3 --control   # ещё поворачивает камеру и меряет отклик

Код выхода 1: что-то не готово, серию не начинать. Кадр, по которому судили: runs/preflight.jpg.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from bot.route import BLACK, ENOUGH, Matcher, small

SIZE = (1152, 720)       # из такого кадра вырезаны шаблоны подсказок и меню
START_NODES = 8          # узлов: старт маршрута
SLOW = 0.15              # с: захват и приметы кадра вместе. Дольше бот не успевает за игрой


def windows():
    """Все видимые окна: (программа, заголовок, размер)."""
    import psutil
    import win32gui
    import win32process
    found = []

    def visit(hwnd, _):
        title = win32gui.GetWindowText(hwnd)
        if win32gui.IsWindowVisible(hwnd) and title:
            try:
                name = psutil.Process(win32process.GetWindowThreadProcessId(hwnd)[1]).name()
            except psutil.Error:
                name = "?"
            found.append((name, title, win32gui.GetClientRect(hwnd)[2:]))
    win32gui.EnumWindows(visit, None)
    return found


def wait_focus(window, seconds=15, clock=time.monotonic, sleep=time.sleep):
    """Ждать, пока человек сам выведет игру вперёд. Ввода нет."""
    end = clock() + seconds
    while not window.focused():
        if clock() >= end:
            return False
        sleep(0.1)
    return True


def check_frame(image):
    """Что не так с кадром: список строк."""
    problems = []
    height, width = image.shape[:2]
    if (width, height) != SIZE:
        problems.append(f"окно {width}x{height}, нужно {SIZE[0]}x{SIZE[1]}: шаблоны подсказок не сработают")
    if np.percentile(image, 99.5) < BLACK:
        problems.append("кадр чёрный: экран заблокирован, RDP отключён или захват не видит игру")
    return problems


def check_start(image, matcher, nodes):
    """(узел, точек) старта или None. nodes: серые кадры первых узлов маршрута."""
    now = matcher.features(small(image))
    found = [(i, r[0]) for i, n in enumerate(nodes) if (r := matcher.compare(now, matcher.features(n)))]
    best = max(found, key=lambda f: f[1], default=None)
    return best if best and best[1] >= ENOUGH else None


def measure(grab, work, times=30, clock=time.perf_counter):
    """p95 секунд на кадр: захват и обработка."""
    spent = []
    for _ in range(times):
        start = clock()
        work(grab())
        spent.append(clock() - start)
    return float(np.percentile(spent, 95))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--game", default="fnaf")
    a.add_argument("--route", type=Path, required=True)
    a.add_argument("--control", action="store_true", help="повернуть камеру и измерить отклик")
    a = a.parse_args()
    from bot.game import GameWindow
    from bot.profile import load
    from bot.reflex import ReflexObserver
    from drive import Drive
    p = load(a.game)
    nodes = [cv2.imdecode(np.fromfile(a.route / f"{i:04d}.jpg", np.uint8), cv2.IMREAD_GRAYSCALE) for i in range(START_NODES)]
    try:
        window = GameWindow(p.processes, p.title, p.required_argument)
    except SystemExit as exc:
        print("Видимые окна (программа | заголовок | размер):")
        for name, title, size in windows():
            print(f"  {name} | {title} | {size[0]}x{size[1]}")
        sys.exit(f"{exc}\nВпишите программу и заголовок игры в профиль bot/games/{a.game}.py")
    drive = Drive(p.counts_per_degree, window)
    if a.control:
        drive.focus()
    elif not window.focused():
        print("Переключитесь на окно игры, жду 15 секунд", flush=True)
        if not wait_focus(window):
            sys.exit("НЕ ГОТОВО: окно игры не впереди. Ничего не нажато")
    time.sleep(0.5)
    image = window.grab()
    Path("runs").mkdir(exist_ok=True)
    cv2.imencode(".jpg", image)[1].tofile("runs/preflight.jpg")
    problems = check_frame(image)
    if p.pause_template and ReflexObserver(p).paused(image):
        problems.append("игра на паузе: снимите и повторите")
    matcher = Matcher(p.fov, p.overlay, p.messages, p.hint)
    start = check_start(image, matcher, nodes)
    print("старт маршрута:", f"узел {start[0]}, точек {start[1]}" if start else "не узнан")
    if not start:
        problems.append("старт маршрута не узнан: не то место, не тот взгляд, графика или угол обзора")
    spent = measure(window.grab, lambda frame: matcher.features(small(frame)))
    print(f"захват и приметы, p95: {spent * 1000:.0f} мс")
    if spent > SLOW:
        problems.append(f"медленно: {spent * 1000:.0f} мс на кадр, нужно до {SLOW * 1000:.0f}")
    if not window.focused():
        problems.append("окно игры ушло с переднего плана: кадры могли быть чужими")
    if p.enemies_model and not Path(p.enemies_model).exists():
        problems.append(f"нет сети врагов: {p.enemies_model}")
    if a.control and not problems:           # неизвестно куда не нажимаем
        from response_check import response, turn
        found = []
        for i in range(6):
            found.append(response(window.grab, lambda: turn(drive, i)))
            time.sleep(1)
        print("отклик, с:", " ".join("нет" if t is None else f"{t:.2f}" for t in found))
        if None in found:
            problems.append("игра отвечает не на каждый ввод")
    print("\n".join(["НЕ ГОТОВО:", *("- " + x for x in problems)]) if problems else "Готово")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
