"""Локальные эталоны успешных действий. Кадры и координаты принадлежат маршруту."""
import json
from pathlib import Path

import cv2
import numpy as np

AREAS = {"breaker": "lever", "door": "opening", "dj": "objective"}


def crop(image, box):
    x, y, right, bottom = box
    if not (0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        raise ValueError(f"Область вне кадра: {box}")
    return image[y:bottom, x:right]


def distance(a, b):
    return float(cv2.absdiff(a, b).mean())


class Evidence:
    """Рычаг, открытый проход или новая цель DJ плюс неизменный ориентир."""
    def __init__(self, kind, before, after, area, anchor):
        if kind not in AREAS or before.shape != after.shape:
            raise ValueError("Нужен тип действия и два кадра одного размера")
        self.kind, self.area, self.anchor = kind, area, anchor
        self.before, self.after = crop(before, area).copy(), crop(after, area).copy()
        self.reference = crop(before, anchor).copy()
        self.change = distance(self.before, self.after)
        if self.change < 12 or self.reference.std() < 8 or distance(self.reference, crop(after, anchor)) > 12:
            raise ValueError("Неразличимые состояния или ненадёжный ориентир")

    def ready(self, frame):
        return (distance(crop(frame, self.anchor), self.reference) <= 12
                and distance(crop(frame, self.area), self.before) < self.change * .35)

    def matches(self, pre, post):
        return (self.ready(pre)
                and distance(crop(pre, self.anchor), crop(post, self.anchor)) <= 12
                and distance(crop(post, self.area), self.after) < self.change * .35
                and distance(crop(pre, self.area), crop(post, self.area)) > self.change * .6)


def load_rules(folder):
    root = Path(folder).resolve()
    path = root / "interactions.json"
    if not path.exists():
        return {}

    def image(name):
        file = (root / name).resolve()
        if not file.is_relative_to(root):
            raise ValueError("Эталон должен находиться в папке маршрута")
        gray = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Не удалось прочитать {name}")
        return cv2.resize(gray, (576, 360), interpolation=cv2.INTER_AREA)

    rules = {}
    for index, row in json.loads(path.read_text(encoding="utf-8")).items():
        kind = row["kind"]
        rules[int(index)] = Evidence(kind, image(row["before"]), image(row["after"]),
                                     row[AREAS[kind]], row["anchor"])
    return rules
