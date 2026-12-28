"""Прогресс одной попытки West Arcade. Номер узла не является доказательством."""
from dataclasses import dataclass
import json
from pathlib import Path
import uuid

import cv2
import numpy as np

BREAKERS = {"breaker_1", "breaker_2", "breaker_3"}
MAX_WAIT = 60.      # дольше стоять после рубильника незачем


@dataclass
class Resume:
    history: object
    mission: "Mission"


class Mission:
    def __init__(self, nodes, template=None, waits=None):
        self.nodes = nodes
        self.waits = waits or {}        # узел -> сколько секунд переждать после ответа игры
        self.template = template
        self.attempt = uuid.uuid4().hex
        self.frame = 0
        self.confirmed = set()
        self.pending = None
        self.final = self.complete = self.ended = False
        self.absent = None

    @classmethod
    def load(cls, route):
        folder = getattr(route, "folder", None)
        if not isinstance(folder, (str, Path)):
            return None
        path = Path(folder) / "west_arcade.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        nodes = {}
        for key, name in data["nodes"].items():
            i = int(key)
            if (i in nodes or name not in BREAKERS | {"final"} or not 0 <= i < len(route.nodes)
                    or route.nodes[i].tap != "e"):
                raise ValueError(f"Проверьте привязку West Arcade: {key} {name}")
            nodes[i] = name
        waits, raw = {}, data.get("waits", {})
        if not isinstance(raw, dict):
            raise ValueError("waits: нужны пары узел и секунды")
        for key, seconds in raw.items():
            if (int(key) not in nodes or type(seconds) not in (int, float) or not 0 < seconds <= MAX_WAIT):
                raise ValueError(f"Проверьте ожидание West Arcade: {key} {seconds}")
            waits[int(key)] = float(seconds)
        template = None
        if "completion" in data:
            file = (path.parent / data["completion"]).resolve()
            if not file.is_relative_to(path.parent.resolve()):
                raise ValueError("Шаблон должен лежать в папке маршрута")
            template = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_GRAYSCALE)
            if (template is None or template.shape[0] > 360 or template.shape[1] > 576
                    or min(template.shape) < 12 or template.std() < 8):
                raise ValueError("Некорректный шаблон завершения")
        return cls(nodes, template, waits)

    def advance(self):
        self.frame += 1

    def summary(self):
        return dict(attempt=self.attempt, frame_id=self.frame, breakers=len(self.confirmed),
                    ids=sorted(self.confirmed), milestone=self.confirmed == BREAKERS,
                    final=self.final, complete=self.complete, ended=self.ended)

    def event(self, reason, node=None):
        return dict(self.summary(), reason=reason, node=node, objective=self.nodes.get(node),
                    pending=self.pending[0] if self.pending else None)

    def press(self, node):
        if self.ended or node not in self.nodes:
            self.pending = None
            return self.event("ended" if self.ended else "unknown", node)
        self.pending = node, self.frame
        return self.event("pending", node)

    def confirm(self, node):
        name = self.nodes.get(node)
        if self.ended or not name:
            return self.event("ended" if self.ended else "unknown", node)
        if not self.pending or self.pending[0] != node:
            return self.event("conflict", node)
        if self.frame <= self.pending[1]:
            return self.event("stale", node)
        self.pending = None
        if name in self.confirmed or name == "final" and self.final:
            return self.event("duplicate", node)
        if name == "final":
            if self.confirmed != BREAKERS:
                return self.event("premature_final", node)
            self.final = True
        else:
            self.confirmed.add(name)
        return self.event("confirmed", node)

    def finish(self, visible):
        if not self.final or self.complete or self.ended:
            return None
        if not visible:
            self.absent = self.frame
        elif self.absent is not None and self.absent < self.frame:
            self.complete = True
            return self.event("completion_screen")
        return None

    def observe(self, gray):
        if self.final and not self.complete and self.template is not None and not self.ended:
            score = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED).max()
            return self.finish(score >= .9)

    def end(self, reason="game_over"):
        self.ended = True
        self.pending = None
        return self.event(reason)
