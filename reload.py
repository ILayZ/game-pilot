"""С паузы или с экрана «Игра окончена»: загрузить последнее сохранение, в конце пауза. Только для FNAF.

Пункты нажимаются мышью; перед нажатием проверяется по картинке, что подсвечен нужный (белый, остальные сиреневые).
"""
import ctypes
import sys
from pathlib import Path

import cv2
import numpy as np
import win32api

from bot.game import GameWindow
from bot.games.fnaf import PROFILE
from bot.reflex import ReflexObserver
from bot.route import ENOUGH, Matcher, small
from bot.series_control import cancelled
from drive import Drive

PAUSE = [245, 324, 377, 430, 484]      # Инвентарь, Продолжить, Настройки, Выйти в главное меню, Выйти из игры
MAIN = [371, 424, 477, 531]            # Играть в Security Breach ... и то же место: Продолжить игру, Новая игра ...
ASK = [452, 506]                       # Да, Нет


POINTER = 0.9            # точек нашего окна на единицу сдвига мыши: игра 1280x800, окно 1152x720
OVER = [426, 478]                      # «Игра окончена»: Повторить попытку, Выйти


def white(image, y, x):
    part = image[y - 14:y + 12, x[0]:x[1]].reshape(-1, 3).astype(int)
    bright = part[part.max(1) > 190]
    return len(bright) > 60 and np.median(bright.max(1) - bright.min(1)) < 40


def choose(drive, rows, want, x):
    """Навести мышь на пункт, убедиться, что он подсвечен, нажать."""
    for _ in range(4):
        hover(drive, sum(x) // 2, rows[want])
        if white(drive.window.grab(), rows[want], x):
            return click(drive, sum(x) // 2, rows[want])
    drive.check()
    stop = getattr(drive, "series_stop_file", None)
    failure = stop.parent/"reload-failed.jpg" if isinstance(stop,Path) else Path("runs/sheet.jpg")
    cv2.imencode(".jpg", drive.window.grab())[1].tofile(failure)
    raise SystemExit(f"Не вижу нужный пункт меню, ничего не нажато. Кадр: {failure}")


def hover(drive, x, y):
    drive.check()
    left, top = drive.window.gui.ClientToScreen(drive.window.hwnd, (0, 0))
    ctypes.windll.user32.SetCursorPos(left + x - 6, top + y)
    drive.wait(0.15)
    if max(abs(a - b) for a, b in zip(win32api.GetCursorPos(), (left + x - 6, top + y))) > 3:
        return nudge(drive, x, y)
    for _ in range(3):
        drive.check()
        drive.mouse(2, 0)
        drive.wait(0.1)
    drive.wait(0.3)


def nudge(drive, x, y):
    """Трансляция держит мышь у себя и передаёт только сдвиги: отвести указатель в угол и отсчитать оттуда."""
    for _ in range(12):
        drive.check()
        drive.mouse(-200, -200)
        drive.wait(0.02)
    dx, dy, steps = round(x / POINTER), round(y / POINTER), 20
    for i in range(steps):
        drive.check()
        drive.mouse(dx * (i + 1) // steps - dx * i // steps, dy * (i + 1) // steps - dy * i // steps)
        drive.wait(0.02)
    drive.wait(0.4)


def click(drive, x, y):
    hover(drive, x, y)
    drive.check()
    try:
        drive.mouse(flags=0x0002)
        drive.wait(0.08)
    finally:
        drive.mouse(flags=0x0004)


def leave(drive):
    """Диалог «Выйти на главный экран?»: нажать «Выйти». Похожий «Выйти на рабочий стол?» отменяется."""
    def text(y, x0=355, x1=795):
        drive.check()
        part = drive.window.grab()[y - 12:y + 12, x0:x1].astype(int)
        return int(((part.max(2) > 190) & (part.max(2) - part.min(2) < 40)).sum())
    if text(339) < 300:                      # строка «Несохраненный прогресс будет утерян!» есть только в нужном диалоге
        if text(319) > 300:
            click(drive, 389, 424)           # «Отмена»
        raise SystemExit("Открылся не тот диалог, выход отменён")
    click(drive, 762, 424)


def arrive(drive, eyes):
    """Дождаться стартовой комнаты: кадр должен совпасть с первым узлом маршрута."""
    matcher = Matcher(PROFILE.fov, PROFILE.overlay, PROFILE.messages, PROFILE.hint)
    start = matcher.features(cv2.imdecode(np.fromfile("routes/west_arcade/0000.jpg", np.uint8), 0))
    for _ in range(60):
        drive.check()
        found = matcher.compare(matcher.features(small(drive.window.grab())), start)
        if found and found[0] >= ENOUGH:
            break
        drive.run("wait:0.5")
    else:
        raise SystemExit("Стартовая комната не появилась")
    drive.run("wait:0.5 esc:0.08 wait:0.6")
    print("загружено, пауза:", eyes.paused(drive.window.grab()))


def main():
    if Path("runs/stop").exists():          # попросили остановить серию между попытками
        raise SystemExit("Серия остановлена файлом runs/stop")
    window = GameWindow(PROFILE.processes, PROFILE.title)
    stop = None
    if "--series-stop-file" in sys.argv:
        try:
            stop = Path(sys.argv[sys.argv.index("--series-stop-file")+1]).resolve()
        except IndexError:
            raise SystemExit("Нет файла остановки серии")
        if not stop.is_relative_to(Path(__file__).parent.resolve()/"runs"):
            raise SystemExit("Файл остановки должен быть внутри runs/")
    drive = (Drive(PROFILE.counts_per_degree, window, cancelled=lambda: cancelled(stop))
             if stop else Drive(PROFILE.counts_per_degree, window))
    eyes = ReflexObserver(PROFILE)
    if stop:
        drive.series_stop_file = stop
        drive.check()   # series must never take back focus after user switched windows
    else:
        drive.focus()
    paused = eyes.paused(window.grab())
    if not paused and any(white(window.grab(), y, (440, 710)) for y in OVER):
        choose(drive, OVER, 0, (440, 710))
        drive.run("wait:12")
        return arrive(drive, eyes)
    if "--dialog" not in sys.argv:         # --dialog: диалог выхода уже открыт
        if not paused:
            raise SystemExit("Игра не на паузе")
        choose(drive, PAUSE, 3, (420, 740))
        drive.run("wait:1.2")
    leave(drive)
    drive.run("wait:14")
    choose(drive, MAIN, 0, (90, 430))
    drive.run("wait:2.5")
    choose(drive, MAIN, 0, (90, 430))
    drive.run("wait:2.5")
    choose(drive, ASK, 0, (200, 300))
    drive.run("wait:12")
    arrive(drive, eyes)


if __name__ == "__main__":
    main()
