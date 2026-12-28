"""Локальная кольцевая запись. Только поток игры меняет кольца."""
from collections import Counter, deque
from pathlib import Path
from queue import Empty, Full, Queue
import json
import threading
import time
import uuid

import cv2
import numpy as np

WINDOW = 12.0
INTERVAL = .2
MAX_BUNDLES = 8


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


class Recorder:
    def __init__(self, root, clock=time.monotonic):
        self.root, self.clock = Path(root), clock
        self.root.mkdir(parents=True, exist_ok=True)
        self.marker = self.root / (uuid.uuid4().hex + ".incomplete")
        self.marker.touch()
        self.frames, self.events = deque(maxlen=64), deque(maxlen=4096)
        self.drops, self.errors = Counter(), deque(maxlen=8)
        self.frame, self.next_sample, self.count = 0, None, 0
        self.queue = Queue(maxsize=1)
        self.logs = Queue(maxsize=256)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def reset(self):
        self.events.clear()
        self.frames.clear()
        self.next_sample = None

    def event(self, kind, **data):
        now = self.clock()
        while self.events and self.events[0]["t"] < now - WINDOW:
            self.events.popleft()
        if len(self.events) == self.events.maxlen:
            self.drops["events"] += 1
        self.events.append(dict(t=now, frame=self.frame, event=kind, **data))

    def capture(self, image):
        now = self.clock()
        self.frame += 1
        while self.frames and self.frames[0][0] < now - WINDOW:
            self.frames.popleft()
        sampled = self.next_sample is None or now + 1e-8 >= self.next_sample
        missed = 0
        if sampled:
            if self.next_sample is None:
                self.next_sample = now
            missed = max(0, int((now - self.next_sample + 1e-8) / INTERVAL))
            self.next_sample += (1 + missed) * INTERVAL
            self.drops["samples"] += missed
            if len(self.frames) == self.frames.maxlen:
                self.drops["samples"] += 1
            # Ограничиваем и размер каждого кадра. JPEG кодирует только фоновый поток.
            h, w = image.shape[:2]
            sample = cv2.resize(image, (min(w, 576), min(h, 360)), interpolation=cv2.INTER_AREA)
            self.frames.append((now, self.frame, sample))
        self.event("capture", sampled=sampled, missed=missed)

    def trigger(self, reason):
        if self.stop.is_set() or self.count >= MAX_BUNDLES:
            self.drops["bundles"] += 1
            return False
        # Ссылки на неизменяемые снимки. Ввод не ждёт ни JPEG, ни диска.
        snapshot = (reason, self.clock(), list(self.frames), list(self.events), dict(self.drops))
        try:
            self.queue.put_nowait(snapshot)
        except Full:
            self.drops["bundles"] += 1
            return False
        self.count += 1
        return True

    def log(self, path, line):
        try:
            self.logs.put_nowait((path, line))
        except Full:
            self.drops["logs"] += 1

    def _write(self, reason, when, frames, events, drops):
        folder = self.root / (uuid.uuid4().hex + ".partial")
        folder.mkdir(parents=True)
        index = []
        for t, frame, image in frames:
            name = f"{frame:08}.jpg"
            ok, raw = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise OSError("JPEG encoding failed")
            (folder / name).write_bytes(raw.tobytes())
            index.append(dict(t=t, frame=frame, file=name))
        payload = dict(version=1, reason=reason, t=when, frames=index, events=events, drops=drops)
        (folder / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, default=scalar),
                                               encoding="utf-8")
        folder.rename(folder.with_suffix(""))

    def _worker(self):
        while not self.stop.is_set() or not self.queue.empty() or not self.logs.empty():
            try:
                try:
                    job = self.queue.get(timeout=.02)
                except Empty:
                    job = None
                if job:
                    self._write(*job)
                for _ in range(32):
                    try:
                        path, line = self.logs.get_nowait()
                    except Empty:
                        break
                    with path.open("a", encoding="utf-8") as file:
                        file.write(line + "\n")
                    print(line, flush=True)
            except Exception as exc:
                self.errors.append(str(exc))

        if not self.errors:
            try:
                self.marker.unlink()
            except OSError as exc:
                self.errors.append(str(exc))

    def close(self, timeout=2):
        self.stop.set()
        self.thread.join(timeout)
        return not self.thread.is_alive()


class RecordedInput:
    """Записываем фактические вызовы после успешного возврата backend."""
    def __init__(self, backend, rec, control):
        self.backend, self.rec, self.control = backend, rec, control

    def key(self, name, pressed):
        self.backend.key(name, pressed)
        self.rec.event("key", key=name, pressed=pressed, control=self.control)

    def click_at(self, point, allowed):
        ok = self.backend.click_at(point, allowed)
        if ok:
            self.rec.event("click", point=point, control=self.control)
        return ok

    def move(self, dx):
        self.backend.move(dx)
        self.rec.event("move", dx=dx, control=self.control)
