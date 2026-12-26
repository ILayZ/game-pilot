"""С паузы или с экрана «Игра окончена»: загрузить последнее сохранение, в конце пауза. Только для FNAF.

Пункты нажимаются мышью; перед нажатием проверяется по картинке, что подсвечен нужный (белый, остальные сиреневые).
"""
import ctypes
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import win32api

from bot.game import GameWindow
from bot.games.fnaf import PROFILE
from bot.reflex import ReflexObserver
from bot.route import ENOUGH, Matcher, small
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
    cv2.imencode(".jpg", drive.window.grab())[1].tofile("runs/sheet.jpg")
    raise SystemExit("Не вижу нужный пункт меню, ничего не нажато. Кадр: runs/sheet.jpg")


def hover(drive, x, y):
    left, top = drive.window.gui.ClientToScreen(drive.window.hwnd, (0, 0))
    ctypes.windll.user32.SetCursorPos(left + x - 6, top + y)
    time.sleep(0.15)
    if max(abs(a - b) for a, b in zip(win32api.GetCursorPos(), (left + x - 6, top + y))) > 3:
        return nudge(drive, x, y)
    for _ in range(3):
        drive.mouse(2, 0)
        time.sleep(0.1)
    time.sleep(0.3)


def nudge(drive, x, y):
    """Трансляция держит мышь у себя и передаёт только сдвиги: отвести указатель в угол и отсчитать оттуда."""
    for _ in range(12):
        drive.mouse(-200, -200)
        time.sleep(0.02)
    dx, dy, steps = round(x / POINTER), round(y / POINTER), 20
    for i in range(steps):
        drive.mouse(dx * (i + 1) // steps - dx * i // steps, dy * (i + 1) // steps - dy * i // steps)
        time.sleep(0.02)
    time.sleep(0.4)


def click(drive, x, y):
    hover(drive, x, y)
    drive.check()
    drive.mouse(flags=0x0002)
    time.sleep(0.08)
    drive.mouse(flags=0x0004)


def leave(drive):
    """Диалог «Выйти на главный экран?»: нажать «Выйти». Похожий «Выйти на рабочий стол?» отменяется."""
    def text(y, x0=355, x1=795):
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
    drive, eyes = Drive(PROFILE.counts_per_degree, window), ReflexObserver(PROFILE)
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
