"""Private per-attempt cooperative stop; F9 is latched via the same file."""
import ctypes
from pathlib import Path


def reason(path):
    if path:
        try:
            return Path(path).read_text(encoding="utf-8").strip() or "stopped"
        except FileNotFoundError:
            pass
    return None


def request(path, why):
    if path:
        try:
            with Path(path).open("x", encoding="utf-8") as file:
                file.write(why)
        except FileExistsError:
            pass


def cancelled(path):
    if not path:
        return False
    if reason(path):
        return True
    if ctypes.windll.user32.GetAsyncKeyState(0x78) & 0x8001:
        request(path,"f9")
        return True
    return False
