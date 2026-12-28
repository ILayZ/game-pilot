"""Окно игры: найти, снять кадр, отправить ввод. Проверки по образцу fnaf_live.py."""
import ctypes
import math
import time
from ctypes import wintypes

import cv2
import numpy as np

SCAN = {"w": 0x11, "a": 0x1E, "d": 0x20, "s": 0x1F, "1": 2, "2": 3, "e": 0x12, "shift": 0x2A, "tab": 0x0F, "enter": 0x1C}   # других клавиш бот не нажимает
MAX_MOUSE = 200          # отсчётов в одном движении мыши
MOUSE_INTERVAL, MOUSE_PARTS = .008, 5  # четыре паузы, до 32 мс внутри обычного такта


def valid_point(point):
    try:
        x,y = point
        return all(type(v) in (float,int) and math.isfinite(v) and 0 <= v < 1 for v in (x,y))
    except (TypeError, ValueError):
        return False


class GameWindow:
    def __init__(self, processes, title, required_argument=None):
        import psutil
        import win32gui
        import win32process
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))   # иначе координаты масштабируются
        self.gui, self.process = win32gui, win32process
        found = []

        def visit(hwnd, _):
            if win32gui.IsWindowVisible(hwnd) and title in win32gui.GetWindowText(hwnd).lower():
                pid = win32process.GetWindowThreadProcessId(hwnd)[1]
                if psutil.Process(pid).name().lower() in processes:
                    found.append((hwnd, pid))
        win32gui.EnumWindows(visit, None)
        if len(found) != 1:
            raise SystemExit(f"Нужно ровно одно окно игры ({title}), найдено {len(found)}")
        self.hwnd, self.pid = found[0]
        if required_argument and required_argument not in psutil.Process(self.pid).cmdline():
            raise SystemExit(f"Запустите игру с параметром {required_argument}: без него бот не работает")

    def focused(self) -> bool:
        return (self.gui.GetForegroundWindow() == self.hwnd
                and self.process.GetWindowThreadProcessId(self.hwnd)[1] == self.pid)

    def center_cursor(self):
        """Курсор в середину игры. Если трансляция его отпустила, повороты и щелчки уходят мимо окна."""
        _, _, width, height = self.gui.GetClientRect(self.hwnd)
        ctypes.windll.user32.SetCursorPos(*self.gui.ClientToScreen(self.hwnd, (width // 2, height // 2)))

    def keep_cursor(self):
        left, top = self.gui.ClientToScreen(self.hwnd, (0, 0))
        _, _, width, height = self.gui.GetClientRect(self.hwnd)
        x, y = self.gui.GetCursorPos()
        if not (left + 50 < x < left + width - 50 and top + 50 < y < top + height - 50):
            self.center_cursor()

    def grab(self):
        """Только клиентская область окна, BGR. Вызывать, когда окно впереди: снимается то, что на экране."""
        _, _, width, height = self.gui.GetClientRect(self.hwnd)
        if width < 320 or height < 200:
            raise RuntimeError("Окно игры свёрнуто или слишком маленькое")
        left, top = self.gui.ClientToScreen(self.hwnd, (0, 0))
        return grab_screen(left, top, width, height)


def grab_screen(left, top, width, height):
    import win32con
    import win32gui
    import win32ui
    screen = win32gui.GetDC(0)
    source = win32ui.CreateDCFromHandle(screen)
    memory, bitmap = source.CreateCompatibleDC(), win32ui.CreateBitmap()
    try:
        bitmap.CreateCompatibleBitmap(source, width, height)
        memory.SelectObject(bitmap)
        memory.BitBlt((0, 0), (width, height), source, (left, top), win32con.SRCCOPY)
        pixels = np.frombuffer(bitmap.GetBitmapBits(True), np.uint8).reshape(height, width, 4)
        return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
    finally:
        memory.DeleteDC()
        source.DeleteDC()
        win32gui.DeleteObject(bitmap.GetHandle())
        win32gui.ReleaseDC(0, screen)


class _Key(ctypes.Structure):
    _fields_ = [("vk", wintypes.WORD), ("scan", wintypes.WORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class _Mouse(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("data", wintypes.DWORD),
                ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class _Union(ctypes.Union):
    _fields_ = [("key", _Key), ("mouse", _Mouse)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("data", _Union)]


class WindowsInput:
    def __init__(self, window=None):
        self.window = window       # если задано, перед поворотом курсор возвращается в окно

    @staticmethod
    def _send(kind, **data):
        event = _Input(kind, _Union(**data))
        if ctypes.windll.user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise RuntimeError("Windows не принял ввод")

    def key(self, name, pressed):
        self._send(1, key=_Key(0, SCAN[name], 0x0008 | (0 if pressed else 0x0002), 0, 0))

    def click_at(self, point, allowed):
        """Absolute client-area click; reject a lost focus or displaced cursor."""
        if not self.window or not valid_point(point) or not allowed():
            return False
        window, gui = self.window, self.window.gui
        _, _, width, height = gui.GetClientRect(window.hwnd)
        if width < 320 or height < 200:
            return False
        left, top = gui.ClientToScreen(window.hwnd, (0,0))
        target = (left + int(point[0] * width), top + int(point[1] * height))
        if not allowed() or not ctypes.windll.user32.SetCursorPos(*target):
            return False
        actual = gui.GetCursorPos()
        if (not allowed() or max(abs(a-b) for a,b in zip(actual,target)) > 2
                or not (left <= actual[0] < left + width and top <= actual[1] < top + height)):
            return False
        under = gui.WindowFromPoint(actual)
        if under != window.hwnd and not ctypes.windll.user32.IsChild(window.hwnd, under):
            return False
        if not allowed():
            return False
        try:
            self._send(0, mouse=_Mouse(0,0,0,0x0002,0,0))
        finally:
            self._send(0, mouse=_Mouse(0,0,0,0x0004,0,0))
        return True

    def move(self, dx):
        if self.window:
            self.window.keep_cursor()
        self._send(0, mouse=_Mouse(dx, 0, 0, 0x0001, 0, 0))


class NoInput:
    """Режим наблюдения: в систему ничего не уходит."""
    def key(self, name, pressed): pass
    def move(self, dx): pass
    def click_at(self, point, allowed): return valid_point(point) and allowed()


class Hands:
    """Держит клавиши. Любое нажатие проверяет allowed(); release() отпускает всё, что было нажато."""
    def __init__(self, backend, allowed, counts_per_degree):
        self.backend, self.allowed, self.scale = backend, allowed, counts_per_degree
        self.down, self.rest = set(), 0.0
        self.last_segments = []  # (время успешной отправки, градусы)

    @property
    def last_turn(self):
        return sum(turn for _, turn in self.last_segments)

    def apply(self, command, until=None):
        """False, если вводить уже нельзя: тогда всё отпущено."""
        self.last_segments = []
        smooth = getattr(command, "smooth", False)
        if not self.allowed():
            self.release()
            return False
        for name in self.down - command.hold:
            self._up(name)
        for name in command.hold - self.down:
            if smooth and not self.allowed():
                self.release()
                return False
            self._down(name)
        if command.tap and command.tap not in self.down:
            if smooth and not self.allowed():
                self.release()
                return False
            self._down(command.tap)     # отпустится на следующем шаге, примерно через 50 мс
        exact = command.turn * self.scale + self.rest
        left = round(exact)
        self.rest = exact - left        # доля отсчёта, довернём на следующем шаге
        if smooth and left:
            return self._smooth_move(left, until)
        while left:                     # прежняя отправка для побега, кнопок, поиска и выключенного флага
            dx = max(-MAX_MOUSE, min(MAX_MOUSE, left))
            self._move(dx)
            left -= dx
        return True

    def click_at(self, point):
        if not valid_point(point) or not self.allowed():
            self.release()
            return False
        self.release()  # no movement keys or held Tab while selecting a camera
        return self.allowed() and self.backend.click_at(point, self.allowed)

    def _move(self, dx):
        self.backend.move(dx)
        self.last_segments.append((time.monotonic(), dx / self.scale))

    def _smooth_move(self, total, until):
        count = max(math.ceil(abs(total) / MAX_MOUSE), min(abs(total), MOUSE_PARTS))
        started = time.monotonic()
        available = max(0., min((count - 1) * MOUSE_INTERVAL,
                                until - started if until is not None else (MOUSE_PARTS - 1) * MOUSE_INTERVAL))
        interval = min(MOUSE_INTERVAL, available / max(1, count - 1))
        sent = 0
        for i in range(count):
            if i:
                pause = started + i * interval - time.monotonic()
                if pause > 0:
                    time.sleep(pause)
            if not self.allowed():
                self.release()  # no unsent whole counts remain queued
                return False
            part = round(total * (i + 1) / count) - sent
            if part:
                self._move(part)
                sent += part
        if not self.allowed():
            self.release()
            return False
        return True

    def _down(self, name):
        self.down.add(name)             # сначала запомнить: при сбое клавишу всё равно отпустим
        self.backend.key(name, True)

    def _up(self, name):
        self.backend.key(name, False)
        self.down.discard(name)

    def release(self):
        failed, self.rest = [], 0.0
        for name in list(self.down):
            try:
                self._up(name)
            except Exception:
                failed.append(name)
        if failed:
            raise RuntimeError(f"Не удалось отпустить клавиши: {failed}")
