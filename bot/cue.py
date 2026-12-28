"""Сигнал West Arcade. Только события, без записи звука и команд движения."""
from collections import deque
from queue import Queue, Full
import math
import threading
import time

import numpy as np

TONES = (687, 1562, 2562, 2609, 3703)
SHARE = .0075        # доля мощности на каждый тон. В записях игры у сигнала 0,8-1,1 %: при 1 % слышны 2 поимки из 12, так 8


def danger(samples, rate):
    """Старое правило GP-17 для сравнения с прежними замерами; в слушателе GP-22 заменено."""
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


# GP-22: правило выбрано по записям от 26 декабря и проверено на новых от 27 декабря.
HOPS, LOCAL_THRESHOLD, REFRACTORY_SECONDS = 16, .5, 5
# Только для сравнительной проверки: 2562 и 2609 Гц разделены 4,7 бина.
# Боковой лепесток Hann может имитировать отсутствующий соседний тон в тишине.
# Чистый тон ±5 Гц даёт <6,2e-5 мощности в трёх бинах соседа; 1e-4 — запас.
# По умолчанию не применяем: правило, выбранное на записях, должно быть воспроизводимо.
LEAKAGE_GUARD = 1e-4


class _LocalContrast:
    def __init__(self, rate, window, reject_leakage=False):
        self.reject_leakage = reject_leakage
        self.hann = np.hanning(window)
        bins = [round(f * window / rate) for f in TONES]
        self.centers = np.array([[k - 1, k, k + 1] for k in bins])
        # Фоновая мощность в 4–12 бинах с каждой стороны, без ±2 другого тона.
        self.neighbors = [np.array([j for j in range(k - 12, k + 13)
                                    if 4 <= abs(j - k) <= 12
                                    and 0 <= j <= window // 2
                                    and all(abs(j - other) > 2 for other in bins if other != k)])
                          for k in bins]

    def scores(self, samples):
        """Пять log10-контрастов или None для тишины/разрыва данных."""
        x = np.asarray(samples, dtype=float)
        if not np.isfinite(x).all():
            return None
        x = x - x.mean()
        scale = np.max(np.abs(x))
        if scale == 0:
            return None
        # Общий множитель сокращается; нормировка защищает от underflow при малой громкости.
        power = np.abs(np.fft.rfft((x / scale) * self.hann)) ** 2
        total = power.sum()
        if total == 0 or not np.isfinite(total):
            return None
        signal = power[self.centers].sum(axis=1)
        if self.reject_leakage and min(signal[2], signal[3]) < LEAKAGE_GUARD * max(signal[2], signal[3]):
            return None
        background = np.array([np.median(power[j]) for j in self.neighbors])
        floor = np.finfo(float).eps * total
        return np.log10(np.maximum(signal, floor) / (3 * np.maximum(background, floor)))


class CueStream:
    def __init__(self, rate, *, reject_leakage=False):
        if rate < 8000:
            raise ValueError("Недостаточная частота дискретизации")
        self.rate = rate
        self.window, self.hop = round(rate * .1), round(rate * .025)
        self.contrast = _LocalContrast(rate, self.window, reject_leakage)
        self.history = deque(maxlen=HOPS)
        self.tail = np.empty(0, dtype=np.float32)
        self.count, self.next_event = 0, 0

    def reset(self):
        """Разрыв записи: не склеивать окна, сохранив отсчёт и паузу после события."""
        self.tail = np.empty(0, dtype=np.float32)
        self.history.clear()

    def feed_scored(self, chunk):
        """Пары (конец окна в отсчётах, min среднего log10-контраста)."""
        data = np.concatenate((self.tail, chunk))
        self.count += len(chunk)
        found = []
        while len(data) >= self.window:
            end = self.count - len(data) + self.window
            scores = self.contrast.scores(data[:self.window])
            if scores is None:
                self.history.clear()
            else:
                self.history.append(scores)
                if len(self.history) == HOPS and end >= self.next_event:
                    score = float(np.mean(self.history, axis=0).min())
                    if score >= LOCAL_THRESHOLD:
                        found.append((end, score))
                        self.next_event = end + REFRACTORY_SECONDS * self.rate
            data = data[self.hop:]
        self.tail = data.copy()
        return found

    def feed(self, chunk):
        """Совместимый интерфейс: только номера отсчётов, без сохранения звука."""
        return [end for end, _ in self.feed_scored(chunk)]


ALERT_MAX_AGE, ALERT_DURATION, ALERT_COOLDOWN = 1., 20., 5.


class DangerAlert:
    """Opt-in, non-directional reaction budget, driven only by the session clock."""
    def __init__(self, log):
        self.log = log
        self.started = self.until = None
        self.rearm_at = float("-inf")
        self.spent = False
        self.logged_actions = set()

    @property
    def active(self):
        return self.started is not None

    def advance(self, now):
        if self.active and now >= self.until:
            self.end(now, "expired")

    def offer(self, now, at, score, session_start):
        self.advance(now)
        if (self.active or session_start is None or
                not isinstance(score, (float, int)) or not math.isfinite(score) or score < LOCAL_THRESHOLD or
                not math.isfinite(at) or not 0 <= now - at <= ALERT_MAX_AGE or
                at < session_start or at < self.rearm_at):
            return False
        self.started, self.until = at, at + ALERT_DURATION
        self.rearm_at = self.until + ALERT_COOLDOWN
        self.spent = False
        self.logged_actions.clear()
        self.log("alert_start", time=now, source_time=at, expires=self.until, score=score)
        return True

    def action(self, now, action, **data):
        if self.active and action not in self.logged_actions:
            self.logged_actions.add(action)
            self.log("alert_action", time=now, action=action, **data)

    def spend(self, now, action, **data):
        if self.active:
            self.spent = True
            self.action(now, action, **data)

    def end(self, now, reason):
        if self.active:
            self.log("alert_end", time=now, source_time=self.started,
                     reason=reason, used=self.spent)
            self.started = self.until = None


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
                    if getattr(device, "discontinuous", False):
                        stream.reset()
                    if len(chunk):
                        if now - last > .15 + len(chunk) / device.rate:
                            stream.reset()
                        last = now
                        for end, score in stream.feed_scored(chunk):
                            at = now - (stream.count - end) / device.rate
                            self._emit("danger_cue", at, rate=device.rate, score=score)
                    self.stop.wait(.02)
            finally:
                device.close()
        except Exception as exc:
            self._emit("audio_error", time.monotonic(), error=str(exc))

    def close(self, timeout=1.):
        self.stop.set()
        self.thread.join(timeout)
        return not self.thread.is_alive()
