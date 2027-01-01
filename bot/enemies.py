"""Маленькая сеть (YOLOv8n, ONNX) через OpenCV: где на кадре враги. Без сети интернет и без новых библиотек."""
import math
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

SIZE = (512, 320)      # вход сети: те же 16:10, что и кадр игры
SURE = 0.4             # ниже этой уверенности не верим
SAME = 0.5             # перекрытие рамок: это один и тот же враг

CHASE_SURE, AHEAD = 0.65, 35      # по записям: слабые рамки у края кадра обычно ложные
FAR, NEAR = 0.12, 0.75            # доля высоты: дальше не страшно, ближе уже поймал


@dataclass(frozen=True)
class Enemy:
    name: str
    sure: float
    angle: float       # градусы от середины кадра, плюс вправо
    height: float      # доля высоты кадра: чем больше, тем ближе
    box: tuple         # x, y, x2, y2 в долях кадра


def rejected(e, names, far=FAR):
    if e.name not in names:
        return "class"
    if e.sure < CHASE_SURE:
        return "confidence"
    if abs(e.angle) >= AHEAD:
        return "angle"
    if not far < e.height < NEAR:
        return "height"
    return None


def chaser(enemies, names):
    """Самый близкий враг впереди, от которого ещё есть смысл бежать, или None."""
    return next((e for e in enemies if rejected(e, names) is None), None)


def decode(out, names, fov=90.0, sure=SURE):
    """Выход YOLOv8 (1, 4+классы, N) -> враги, самые близкие первыми."""
    rows = out[0].T
    scores = rows[:, 4:4 + len(names)]
    kind, best = scores.argmax(1), scores.max(1)
    keep = best >= sure
    rows, kind, best = rows[keep], kind[keep], best[keep]
    if not len(rows):
        return []
    boxes = np.column_stack([rows[:, 0] - rows[:, 2] / 2, rows[:, 1] - rows[:, 3] / 2, rows[:, 2], rows[:, 3]])
    found = []
    for i in np.array(cv2.dnn.NMSBoxes(boxes.tolist(), best.tolist(), sure, SAME)).flatten():
        x, y, w, h = boxes[i] / (SIZE[0], SIZE[1], SIZE[0], SIZE[1])
        x, y, x2, y2 = (float(min(1, max(0, v))) for v in (x, y, x + w, y + h))
        angle = math.degrees(math.atan(((x + x2) - 1) * math.tan(math.radians(fov / 2))))
        found.append(Enemy(names[kind[i]], float(best[i]), angle, y2 - y, (x, y, x2, y2)))
    return sorted(found, key=lambda e: -e.height)


class Detector:
    def __init__(self, path, names, fov=90.0):
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.names, self.fov = names, fov

    def look(self, image, sure=SURE):
        self.net.setInput(cv2.dnn.blobFromImage(image, 1 / 255, SIZE, swapRB=True))
        return decode(self.net.forward(), self.names, self.fov, sure)


class Watcher:
    """Смотрит последний кадр в своём потоке. seen: (время кадра, враги)."""
    def __init__(self, detector):
        self.detector, self.seen, self.error = detector, (float("-inf"), []), None
        self.profile, self._lock = None, threading.Lock()
        self._next, self._wake, self._stop = None, threading.Event(), False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def show(self, image, now):
        with self._lock:
            if self._stop:
                return
            if self.profile:
                self.profile.count("submitted")
                if self._next is not None:
                    self.profile.count("replaced")
            self._next = (now, image, time.monotonic())
        self._wake.set()

    def _run(self):
        while not self._stop:
            self._wake.wait(0.5)
            self._wake.clear()
            if self._stop:
                return
            with self._lock:
                job, self._next = self._next, None
            if job:
                try:
                    start = time.monotonic()
                    result = self.detector.look(job[1])
                    if self.profile:
                        self.profile.add("queue", start - job[2])
                        self.profile.add("inference", time.monotonic() - start)
                        self.profile.count("processed")
                    self.seen = (job[0], result)
                except Exception as error:         # бот должен идти и без зрения
                    self.error = repr(error)
                    return

    def close(self) -> bool:
        with self._lock:
            self._stop, self._next = True, None
        self._wake.set()
        self._thread.join(2)
        return not self._thread.is_alive()
