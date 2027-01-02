"""Захват и ввод бота на Windows без игры: своё тестовое окно вместо неё (#109).

    python windows_smoke.py          # код выхода 1: что-то не сработало

Проверяет настоящие GameWindow, WindowsInput, Hands и Drive: кадр, клавиши, поворот мышью, отказ при чужом окне впереди, F9.
Ввод идёт только в собственное окно. Про игру, трансляцию и скорость на машине с игрой не говорит ничего.
"""
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TITLE, OTHER, SIZE = "synthetic target window", "synthetic other window", (1152, 720)
COLOR = (40, 120, 200)   # BGR верхней полосы
F9_SCAN = 0x43
LIMIT = 2.0              # с: сколько ждать ответа окна


def target(title):
    """Тестовое окно: полоса известного цвета, узор едет за мышью, нижний квадрат белеет, пока держат W. Печатает события."""
    import ctypes
    import tkinter as tk
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    root = tk.Tk()
    root.title(title)
    root.geometry(f"{SIZE[0]}x{SIZE[1]}+20+20")
    c = tk.Canvas(root, width=SIZE[0], height=SIZE[1], bg="#404040", highlightthickness=0)
    c.pack()
    rng = np.random.default_rng(0)
    for x, y, w, g in zip(rng.integers(-800, 1900, 500), rng.integers(100, 560, 500), rng.integers(20, 90, 500), rng.integers(0, 255, 500)):
        c.create_rectangle(x, y, x + w, y + w, fill=f"#{g:02x}{g:02x}{g:02x}", width=0, tags="world")
    c.create_rectangle(0, 0, SIZE[0], 80, fill="#{2:02x}{1:02x}{0:02x}".format(*COLOR), width=0)
    c.create_rectangle(0, 600, SIZE[0], SIZE[1], fill="#101010", width=0)
    box = c.create_rectangle(500, 620, 600, 700, fill="#101010", width=0)
    last = [None]

    def say(kind, value):
        print(json.dumps([kind, value]), flush=True)

    def move(event):
        if last[0] is not None:
            c.move("world", last[0] - event.x, 0)
        last[0] = event.x

    def key(event, down):
        say("down" if down else "up", event.keysym.lower())
        if event.keysym.lower() == "w":
            c.itemconfig(box, fill="#ffffff" if down else "#101010")
    root.bind("<Motion>", move)
    root.bind("<KeyPress>", lambda e: key(e, True))
    root.bind("<KeyRelease>", lambda e: key(e, False))
    root.after(300, lambda: say("ready", 1))
    root.after(120000, root.destroy)
    root.mainloop()


def until(ready, limit=LIMIT):
    """Секунд до ready() или None."""
    start = time.perf_counter()
    while time.perf_counter() - start < limit:
        if ready():
            return time.perf_counter() - start
    return None


def f9(drive, pressed):
    """Нажать F9 и узнать, видна ли она. Отпускается при любом исходе."""
    from bot.game import _Key
    drive.check()
    try:
        drive.input._send(1, key=_Key(0, F9_SCAN, 0x0008, 0, 0))
        return until(pressed) is not None
    finally:
        drive.input._send(1, key=_Key(0, F9_SCAN, 0x000A, 0, 0))


def exercise(window, drive, hands, open_other, pressed, check):
    """Весь ввод. Фокус проверяется прямо перед каждой отправкой, зажатое отпускается при любом исходе."""
    from response_check import response, turn
    command = lambda *keys: SimpleNamespace(hold=set(keys), tap=None, turn=0, smooth=False)
    lit = lambda: window.grab()[660, 550].min() > 200

    def apply(*keys):
        if not hands.apply(command(*keys)):
            raise SystemExit("Тестовое окно потеряло фокус, остановка")
    try:
        down, up = [], []
        for _ in range(10):
            apply("w")
            down.append(until(lit))
            apply()
            up.append(until(lambda: not lit()))
        good = None not in down + up
        check("W нажата и отпущена 10 раз", good, f"до картинки p50 {np.median(down) * 1000:.0f} мс, худшее {max(down) * 1000:.0f}" if good else (down, up))
        turns = []
        for i in range(6):
            turns.append(response(window.grab, lambda: turn(drive, i)))
            time.sleep(.2)
        check("поворот мышью 6 раз", None not in turns, turns)
        apply("w")
        until(lit)
        other = open_other()
        check("чужое окно впереди: бот это видит", other.focused() and not window.focused())
        check("и отказывается вводить", hands.apply(command("w")) is False and not hands.down)
        drive.focus()
        check("F9 видна", f9(drive, pressed))
    finally:
        hands.release()


def main():
    import ctypes

    import cv2

    from bot.game import GameWindow, Hands, WindowsInput
    from drive import Drive
    names = tuple({Path(sys.executable).name.lower(), "python.exe"})
    results, children = {}, []

    def check(name, ok, note=""):
        results[name] = bool(ok)
        print(("ДА " if ok else "НЕТ"), name, note, flush=True)

    def start(title):
        child = subprocess.Popen([sys.executable, __file__, "--target", title], stdout=subprocess.PIPE, text=True)
        children.append(child)
        child.stdout.readline()
        return GameWindow(names, title)

    def open_other():
        other = start(OTHER)
        Drive(3.0, other).focus()
        return other

    def pressed():
        return ctypes.windll.user32.GetAsyncKeyState(0x78) & 0x8001
    print("экран", [ctypes.windll.user32.GetSystemMetrics(i) for i in (0, 1)])
    try:
        window = start(TITLE)
        drive = Drive(3.0, window)
        drive.focus()
        check("окно найдено и впереди", window.focused())
        window.center_cursor()
        time.sleep(.3)
        image = window.grab()
        Path("runs").mkdir(exist_ok=True)
        cv2.imwrite("runs/smoke.png", image)
        check("размер кадра", image.shape[:2] == SIZE[::-1], image.shape)
        check("цвет кадра", np.abs(image[40, 200:900].astype(int) - COLOR).max() <= 2, image[40, 500])
        spent = []
        for _ in range(60):
            t = time.perf_counter()
            window.grab()
            spent.append((time.perf_counter() - t) * 1000)
        print(f"захват, мс: p50 {np.percentile(spent, 50):.0f}, p95 {np.percentile(spent, 95):.0f}")
        pressed()                    # сбросить старое нажатие
        exercise(window, drive, Hands(WindowsInput(window), window.focused, 3.0), open_other, pressed, check)
    finally:
        for child in children:
            child.kill()
    sys.exit(not all(results.values()))


if __name__ == "__main__":
    target(sys.argv[2]) if sys.argv[1:2] == ["--target"] else main()
