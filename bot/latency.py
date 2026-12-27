"""Расписание детектора и замеры такта. Время в секундах до формирования отчёта."""
from collections import Counter, deque
from pathlib import Path
import platform
import os
import queue
import threading
import time

import cv2
import numpy as np


class Cadence:
    def __init__(self, hz):
        self.period = 1 / hz
        self.deadline = None

    def due(self, at):
        if self.deadline is None:
            self.deadline = at
        lag = at - self.deadline + 1e-8
        if lag < 0:
            return False
        self.deadline += (1 + int(lag / self.period)) * self.period
        return True


class Profile:
    def __init__(self, hz, warmup=5.):
        self.hz, self.warmup = hz, warmup
        self.start = self.last = self.cpu = self.end = None
        self.counts = Counter()
        self.samples = {k: deque(maxlen=60000) for k in (
            "capture", "queue", "inference", "frame_age", "policy", "dispatch",
            "escape", "jitter", "tick")}
        self.size = None
        self.lock = threading.Lock()

    def tick(self, at, period=.05):
        if self.start is None:
            self.start = at + self.warmup
        if at >= self.start:
            if self.cpu is None:
                self.cpu = time.process_time()
            if self.last is not None:
                self.add("jitter", abs(at - self.last - period))
            self.last = at
            self.count("ticks")

    def count(self, name):
        with self.lock:
            if self.cpu is not None and not self.end:
                self.counts[name] += 1

    def add(self, name, seconds):
        with self.lock:
            if self.cpu is not None and not self.end:
                self.samples[name].append(seconds * 1000)

    def finish(self):
        with self.lock:
            if self.end is None:
                self.end = time.monotonic(), time.process_time()

    def report(self):
        self.finish()
        end, cpu = self.end
        elapsed = max(0., end - self.start) if self.cpu is not None else 0.
        def summary(values):
            quantiles = np.percentile(values, [50, 95, 99]).round(3).tolist() if values else [None]*3
            return dict(n=len(values), p50=quantiles[0], p95=quantiles[1], p99=quantiles[2])
        return dict(hz=self.hz, warmup_s=self.warmup, seconds=elapsed, size=self.size,
                    cpu=platform.processor() or platform.machine(), logical_cpus=os.cpu_count(),
                    os=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                    opencv=cv2.__version__, threads=cv2.getNumThreads(),
                    process_cpu_pct=100 * (cpu-self.cpu) / elapsed if elapsed else None,
                    processed_fps=self.counts["processed"] / elapsed if elapsed else None,
                    counts=dict(self.counts), ms={k: summary(v) for k, v in self.samples.items()})


class RunWriter:
    """Обычные снимки и JSONL без ожидания JPEG, диска или консоли на такте."""
    def __init__(self, path):
        self.path = Path(path)
        self.folder = self.path.with_suffix("")
        self.index = max((int(p.stem) + 1 for p in self.folder.glob("*.jpg")
                          if p.stem.isdecimal()), default=0)
        self.jobs = queue.Queue(maxsize=256)
        self.slots = threading.BoundedSemaphore(4)
        self.stop = threading.Event()
        self.errors = deque(maxlen=8)
        self.drops = Counter()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def save(self, image):
        if self.slots.acquire(blocking=False):
            name = f"{self.index:03d}.jpg"
            try:
                self.jobs.put_nowait((name, image))
                self.index += 1
                return name
            except queue.Full:
                self.slots.release()
        self.drops["frames"] += 1
        return None

    def log(self, line):
        try:
            self.jobs.put_nowait((None, line))
        except queue.Full:
            self.drops["logs"] += 1

    def _run(self):
        while not self.stop.is_set() or not self.jobs.empty():
            try:
                name, data = self.jobs.get(timeout=.03)
            except queue.Empty:
                continue
            try:
                if name:
                    self.folder.mkdir(exist_ok=True)
                    ok, raw = cv2.imencode(".jpg", data)
                    if not ok:
                        raise OSError("JPEG encoding failed")
                    (self.folder / name).write_bytes(raw.tobytes())
                else:
                    with self.path.open("a", encoding="utf-8") as file:
                        file.write(data + "\n")
                    print(data, flush=True)
            except Exception as exc:
                self.errors.append(str(exc))
            finally:
                if name:
                    self.slots.release()

    def close(self):
        self.stop.set()
        self.thread.join(2)
        return not self.thread.is_alive()
