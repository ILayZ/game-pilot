"""Сигнал West Arcade. Только события, без записи звука и команд движения."""
from queue import Queue, Full
import threading
import time

import numpy as np

TONES = (687, 1562, 2562, 2609, 3703)
SHARE = .0075        # доля мощности на каждый тон. В записях игры у сигнала 0,8-1,1 %: при 1 % слышны 2 поимки из 12, так 8


def danger(samples, rate):
    """Проверить последние 100 мс моно, амплитуда в диапазоне ±1."""
    n = round(.1 * rate)
    if rate < 8000 or len(samples) < n:
        return False
    x = np.asarray(samples[-n:], dtype=float)
    power = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(n))) ** 2
    total = power.sum()
    if not np.isfinite(total) or total < 1e-10 * n * n:
        return False
    # Ближайшая частота БПФ и по одному соседу с каждой стороны.
    for tone in TONES:
        k = round(tone * n / rate)
        if power[k-1:k+2].sum() < SHARE * total:
            return False
    return True


class CueStream:
    def __init__(self, rate):
        if rate < 8000:
            raise ValueError("Недостаточная частота дискретизации")
        self.rate = rate
        self.window, self.hop = round(rate * .1), round(rate * .025)
        self.tail = np.empty(0, dtype=np.float32)
        self.count, self.next_event = 0, 0

    def feed(self, chunk):
        """Номера отсчётов конца окон с сигналом относительно начала потока."""
        data = np.concatenate((self.tail, chunk))
        self.count += len(chunk)
        found = []
        while len(data) >= self.window:
            end = self.count - len(data) + self.window
            if end >= self.next_event and danger(data[:self.window], self.rate):
                found.append(end)
                self.next_event = end + self.rate
            data = data[self.hop:]
        self.tail = data.copy()
        return found


def loopback():
    from .sound import Loopback
    return Loopback()


class Listener:
    def __init__(self, source=loopback):
        self.events = Queue(maxsize=32)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(source,), daemon=True, name="WestArcadeAudio")
        self.thread.start()

    def _emit(self, kind, at, **data):
        try:
            self.events.put_nowait((kind, at, data))
        except Full:
            pass

    def _run(self, source):
        try:
            device = source()
            try:
                stream = CueStream(device.rate)
                last = time.monotonic()
                while not self.stop.is_set():
                    chunk = device.read()
                    now = time.monotonic()
                    if len(chunk):
                        if now - last > .15 + len(chunk) / device.rate:
                            stream = CueStream(device.rate)
                        last = now
                        for end in stream.feed(chunk):
                            at = now - (stream.count - end) / device.rate
                            self._emit("danger_cue", at, rate=device.rate)
                    self.stop.wait(.02)
            finally:
                device.close()
        except Exception as exc:
            self._emit("audio_error", time.monotonic(), error=str(exc))

    def close(self, timeout=1.):
        self.stop.set()
        self.thread.join(timeout)
        return not self.thread.is_alive()
