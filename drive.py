"""Пошаговое управление игрой: последовательность действий, затем кадр в runs/now.jpg.

    python drive.py                              # только снять кадр
    python drive.py "w+shift:1.5 turn:-30 e:0.1 wait:0.5"
    python drive.py --pause "w:1"                # снять с паузы (esc), выполнить, снова пауза, кадр ДО паузы
Клавиши держатся указанное число секунд. shot: промежуточный снимок в runs/sheet.jpg. watch:с: ждать движения в кадре, без движения остаток пропускается. turn/look: градусы вправо/вниз, click: левая кнопка.
Ввод идёт только в окно streaming_client и только пока оно впереди.
"""
import argparse, ctypes, time
from pathlib import Path

import cv2
import numpy as np

from bot import game
from bot.game import WindowsInput, _Mouse

KEYS = {"w": 0x11, "a": 0x1E, "s": 0x1F, "d": 0x20, "e": 0x12, "q": 0x10, "f": 0x21, "r": 0x13, "c": 0x2E,
        "1": 2, "2": 3, "3": 4, "shift": 0x2A, "ctrl": 0x1D, "space": 0x39, "tab": 0x0F, "enter": 0x1C, "esc": 0x01,
        "up": 0xE048, "down": 0xE050, "left": 0xE04B, "right": 0xE04D}
OUT = Path(__file__).parent / "runs"


class Drive:
    def __init__(self, scale, window=None, cancelled=None):      # "[streaming]" подходит и Big Picture, и самой игре
        self.window = window or game.GameWindow(("streaming_client.exe",), "[streaming]")
        self.input, self.scale = WindowsInput(), scale
        self.cancelled = cancelled
        self.down, self.shots = [], []

    def focus(self):
        if self.window.focused():
            return
        user = ctypes.windll.user32
        user.keybd_event(0x12, 0, 0, 0)     # Alt: без него Windows не отдаёт фокус фоновой программе
        user.SetForegroundWindow(self.window.hwnd)
        user.keybd_event(0x12, 0, 2, 0)
        time.sleep(0.4)
        if not self.window.focused():
            raise SystemExit("Не удалось вывести окно трансляции вперёд")

    def key(self, name, pressed):
        code = KEYS[name]
        flags = 0x0008 | (0 if pressed else 0x0002) | (0x0001 if code > 0xFF else 0)
        self.input._send(1, key=game._Key(0, code & 0xFF, flags, 0, 0))

    def mouse(self, dx=0, dy=0, flags=1):
        self.input._send(0, mouse=_Mouse(dx, dy, 0, flags, 0, 0))

    def hold(self, names, seconds):
        try:
            for n in names:
                self.check()
                if n == "click":
                    self.window.center_cursor()     # щелчок только внутри игры
                self.down.append(n)
                self.mouse(flags=0x0002) if n == "click" else self.key(n, True)
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                self.check()
                time.sleep(0.01)
        finally:
            for n in reversed(self.down):
                self.mouse(flags=0x0004) if n == "click" else self.key(n, False)
            self.down.clear()

    def check(self):
        if self.cancelled is not None and self.cancelled():
            raise SystemExit("Попытка остановлена")
        if not self.window.focused():
            raise SystemExit("Окно трансляции потеряло фокус, остановка")

    def wait(self, seconds):
        if self.cancelled is None:
            time.sleep(seconds)
            return
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check()
            time.sleep(min(.05, max(0., end-time.monotonic())))
        self.check()

    def rotate(self, degrees, vertical=False):
        total, sent, steps = degrees * self.scale, 0, max(1, int(abs(degrees) / 6))
        for i in range(1, steps + 1):
            self.check()
            part = round(total * i / steps) - sent
            sent += part
            self.mouse(0, part) if vertical else self.mouse(part, 0)
            time.sleep(0.016)

    def run(self, script):
        for item in script.split():
            what, _, amount = item.partition(":")
            amount = float(amount or 0.08)
            if what == "shot":
                self.shots.append(self.window.grab())
            elif what == "watch":
                if not self.watch(amount):
                    break
            elif what == "center":
                self.window.center_cursor()
            elif what == "wait":
                self.wait(amount)
            elif what in ("turn", "look"):
                self.rotate(amount, what == "look")
            else:
                self.hold(what.split("+"), amount)

    def watch(self, seconds, area=60):
        """Ждать движения в неподвижном кадре. True: в кадре появилось что-то крупное, снимок добавлен в лист."""
        view = lambda: cv2.GaussianBlur(cv2.cvtColor(cv2.resize(self.window.grab(), (160, 100)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        time.sleep(0.15)
        back, end = view(), time.monotonic() + seconds
        while time.monotonic() < end:
            self.check()
            mask = (cv2.absdiff(view(), back) > 14).astype(np.uint8)
            mask[72:, :60] = 0               # оружие в руке
            mask[70:92, 20:140] = 0          # субтитры и полоса бега
            mask[24:76, 140:152] = 0         # заряд бластера
            stats = cv2.connectedComponentsWithStats(mask)[2][1:]
            if any(s[4] > area and s[3] > 9 for s in stats):
                self.shots.append(self.window.grab())
                return True
            time.sleep(0.03)
        return False

    def shot(self, name):
        self.check()
        frame = self.window.grab()
        OUT.mkdir(exist_ok=True)
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        (OUT / name).write_bytes(data.tobytes())
        return frame


def main():
    a = argparse.ArgumentParser()
    a.add_argument("script", nargs="?", default="")
    a.add_argument("--pause", action="store_true")
    a.add_argument("--scale", type=float, default=10.75, help="отсчётов мыши на градус")
    a.add_argument("--out", default="now.jpg")
    a = a.parse_args()
    drive = Drive(a.scale)
    drive.focus()
    if a.pause:
        drive.run("esc:0.08 wait:0.35")
    drive.run(a.script)
    if a.script:
        time.sleep(0.12)                    # задержка трансляции
    frame = drive.shot(a.out)
    if a.pause:
        drive.run("esc:0.08")
    # Лист из всех снимков shot и последнего кадра, осветлённый: игра очень тёмная
    size = (1152, 720) if not drive.shots else (800, 500)
    images = [cv2.convertScaleAbs(cv2.resize(x, size), alpha=1.5, beta=10) for x in [*drive.shots, frame]]
    if len(images) > 1 and len(images) % 2:
        images.append(np.zeros_like(images[0]))
    sheet = np.vstack([np.hstack(images[i:i + 2]) for i in range(0, len(images), 2)])
    (OUT / "sheet.jpg").write_bytes(cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
    print(drive.window.gui.GetWindowText(drive.window.hwnd), frame.shape)


if __name__ == "__main__":
    main()
