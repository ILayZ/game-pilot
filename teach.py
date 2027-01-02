"""Показ маршрута: те же команды, что у drive.py, но с записью опорных кадров.

    python teach.py routes/имя "turn:-90 w+shift:2.7"     # игра на паузе: снять, выполнить, пауза; узлы дописываются
    python teach.py routes/имя --undo 12                  # выбросить последние 12 узлов
"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np

from bot.profile import load
from bot.reflex import ReflexObserver
from bot.route import ENOUGH, STEP, Matcher, Node, Route, small
from drive import Drive


class Teacher(Drive):
    def __init__(self, scale, window=None):
        super().__init__(scale, window)
        self.nodes, self.heading, self.last = [], 0.0, 0.0

    def mouse(self, dx=0, dy=0, flags=1):
        super().mouse(dx, dy, flags)
        if flags == 1:
            self.heading += dx / self.scale

    def node(self, tap=None):
        hold = frozenset(k for k in self.down if k in ("w", "a", "s", "d", "shift"))
        heading = self.heading
        self.nodes.append(Node(hold, heading, tap, small(self.window.grab())))
        self.last = time.monotonic()

    def hold(self, names, seconds):
        tap = next((n for n in names if n in ("e", "1", "2", "3", "click")), None)
        if tap:
            self.node(tap)
        super().hold(names, seconds)

    def check(self):
        super().check()
        if set(self.down) & {"w", "a", "s", "d"} and time.monotonic() - self.last >= STEP:
            self.node()

    def rotate(self, degrees, vertical=False):
        super().rotate(degrees, vertical)
        time.sleep(0.15)                 # пусть картинка догонит поворот
        self.node()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("script", nargs="?", default="")
    a.add_argument("--undo", type=int, default=0)
    a.add_argument("--game", default="fnaf")
    a = a.parse_args()
    old, file = [], a.folder / "route.json"
    if file.exists():
        for i, n in enumerate(json.loads(file.read_text(encoding="utf-8"))):
            image = cv2.imdecode(np.fromfile(a.folder / f"{i:04d}.jpg", np.uint8), cv2.IMREAD_GRAYSCALE)
            old.append(Node(frozenset(n["hold"]), n["heading"], n.get("tap"), image, after=n.get("after", 0.0)))
    if a.undo:
        old = old[:-a.undo]
    if a.script:
        profile = load(a.game)
        drive = Teacher(profile.counts_per_degree)
        drive.focus()
        eyes = ReflexObserver(profile)
        if eyes.paused(drive.window.grab()):
            drive.run("esc:0.08 wait:0.45")
        drive.heading = old[-1].heading if old else 0.0
        drive.window.center_cursor()
        if old:                          # встать точно по последнему кадру
            matcher = Matcher(profile.fov, profile.overlay, profile.messages, profile.hint, profile.hide)
            found = matcher.compare(matcher.features(small(drive.window.grab())), matcher.features(old[-1].image))
            print("место:", found and (found[0], round(found[1], 1), round(found[2], 2)))
            if found and found[0] >= ENOUGH and abs(found[1]) > 0.7:
                Drive.rotate(drive, found[1])
                drive.heading = old[-1].heading
                time.sleep(0.15)
        if not old:
            drive.node()                 # откуда начинаем
        try:
            drive.run(a.script)
        finally:
            time.sleep(0.12)
            last = drive.window.grab()
            drive.run("esc:0.08 wait:0.2")
        old += drive.nodes
        images = [cv2.convertScaleAbs(cv2.resize(x, (800, 500)), alpha=1.6, beta=12) for x in [*drive.shots, last]]
        if len(images) % 2:
            images.append(np.zeros_like(images[0]))
        cv2.imencode(".jpg", np.vstack([np.hstack(images[i:i + 2]) for i in range(0, len(images), 2)]))[1].tofile("runs/sheet.jpg")
    Route.save(a.folder, old)
    print("узлов:", len(old))


if __name__ == "__main__":
    main()
