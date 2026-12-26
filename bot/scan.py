"""Обзор вокруг себя: 6 снимков через 60 градусов, один лист, один вопрос Gemini: куда идти."""
import json

import cv2
import numpy as np

from .motor import TURN_SPEED, Command
from .reflex import STILL
from .strategist import angle

SHOTS = 6                # угол обзора 90 градусов, соседние снимки перекрываются
STEP = 360 / SHOTS
SETTLE = 0.3             # с: после поворота ждём, пока дойдёт картинка трансляции
FALLBACK = 120           # если Gemini не ответил: уйти хотя бы не туда, где упёрлись
PROMPT = """These 6 numbered screenshots from a video game were taken from one spot, turning right by 60 degrees each time.
Choose where the player should walk. Prefer an open floor, corridor, doorway or door leading far away. Never choose a wall or furniture that is close, and avoid enemies.
The player walked in the direction of screenshot 1 and got blocked, so screenshot 4 shows the way back. Choose 4 only if no other screenshot has a way on.{goal}
Reply with JSON only: {{"tile": 1 to 6, "x": where to walk inside that screenshot, 0 = its left edge, 1000 = its right edge, "why": "a few words"}}"""
GOAL = "\nThe goal: {}. If the way towards it is visible, choose it."


def sheet(shots):
    tiles = []
    for number, shot in enumerate(shots, 1):
        tile = cv2.resize(shot, (426, 266), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (34, 36), (0, 0, 0), -1)
        cv2.putText(tile, str(number), (7, 28), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        tiles.append(tile)
    return np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])


def alike(shots) -> bool:
    """Камера не повернулась: мышь не доходит до игры или открыто меню."""
    small = [cv2.resize(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (64, 40)).astype(np.float32) for s in shots]
    small = [(s - s.mean()) / (s.std() + 1) for s in small]
    return all(np.abs(s - small[0]).mean() < STILL for s in small[1:])


def parse(text, fov=90.0) -> float:
    """Ответ -> градусы вправо от первого снимка. ValueError, если формат не тот."""
    data = json.loads(text)
    if not isinstance(data, dict) or data.get("tile") not in range(1, SHOTS + 1) \
            or type(data.get("x")) not in (int, float) or not 0 <= data["x"] <= 1000:
        raise ValueError(f"не выбран снимок: {text[:100]}")
    return (data["tile"] - 1) * STEP + angle(data["x"], fov)


class Scan:
    """step() на каждом такте. ask(лист) начинает запрос, answer() отдаёт ответ. done: можно идти."""
    def __init__(self, ask, now):
        self.ask, self.shots, self.asked, self.done = ask, [], False, False
        self.left, self.ready_at, self.at, self.turned = 0.0, now + SETTLE, now, 0.0
        self.chosen = self.stuck_camera = False

    def answer(self, degrees):
        target = FALLBACK if degrees is None else degrees
        self.left = (target - self.turned + 180) % 360 - 180
        self.chosen = True

    def step(self, image, now) -> Command:
        limit, self.at = TURN_SPEED * min(now - self.at, 0.2), now
        if self.left:
            turn = max(-limit, min(limit, self.left))
            self.left -= turn
            self.turned += turn
            self.ready_at = now + SETTLE
            return Command(turn=turn)
        if self.chosen:
            self.done = now >= self.ready_at
        elif not self.asked and now >= self.ready_at:
            self.shots.append(image)
            if len(self.shots) < SHOTS:
                self.left = STEP
            elif alike(self.shots):
                self.stuck_camera = True
                self.answer(None)       # спрашивать не о чем
            else:
                self.asked = True
                self.ask(sheet(self.shots))
        return Command()
