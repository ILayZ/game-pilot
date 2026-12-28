"""Action -> какие клавиши держать, что нажать один раз и насколько повернуть. Без ввода в систему."""
from collections import deque
from dataclasses import dataclass

from .policy import Action, Do, Turn

ANGLE = {Turn.NONE: 0, Turn.LEFT: -45, Turn.RIGHT: 45, Turn.AROUND: 180}
TURN_SPEED = 360     # градусов в секунду
SETTLE = 1.5         # с: после нажатия верим только более свежим наблюдениям, иначе TAB закроет часы обратно


@dataclass(frozen=True)
class Command:
    hold: frozenset = frozenset()
    tap: str | None = None
    turn: float = 0.0      # градусы, плюс вправо
    smooth: bool = False   # обычный поворот по маршруту; не побег/поиск/кнопка


class Motor:
    def __init__(self, profile):
        self.taps, self.press = profile.taps, profile.press
        self.hold = {Do.EXPLORE: frozenset({"w"}), Do.BACK_OFF: frozenset({"w"}), Do.FLEE: profile.run}
        self.turned = None          # (basis, turn), который уже начат
        self.left = 0.0             # сколько градусов осталось
        self.heading, self.past = 0.0, deque(maxlen=400)   # куда повёрнута камера и (время, направление), около 20 с
        self.last_tap = float("-inf")
        self.last_key = None
        self.at = None

    def _remaining(self, action):
        """Стороны названы по кадру, снятому в basis. С тех пор камера могла повернуться, вычитаем это."""
        then = next((h for at, h in reversed(self.past) if at <= action.basis), self.heading)
        turned = self.heading - then
        left = (ANGLE[action.turn] if action.degrees is None else action.degrees) - turned
        return left if not turned else (left + 180) % 360 - 180

    def step(self, action: Action, now: float) -> Command:
        command = self._step(action, now)
        self.heading += command.turn
        self.past.append((now, self.heading))
        return command

    def _step(self, action: Action, now: float) -> Command:
        elapsed = 0.0 if self.at is None else min(now - self.at, 0.2)
        self.at = now
        if now < self.last_tap + self.press.get(self.last_key, 0.0):
            return Command(frozenset({self.last_key}))   # дожимаем, что бы ни решила политика
        if action.do in self.taps:
            self.left = 0.0
            if action.basis < self.last_tap + SETTLE:
                return Command()
            self.last_tap, self.last_key = now, self.taps[action.do]
            return Command(tap=self.last_key)
        if action.do not in self.hold:
            self.left = 0.0
            return Command()
        if action.basis is None:
            self.left = 0.0
        elif self.turned != (action.basis, action.turn):
            self.turned, self.left = (action.basis, action.turn), float(self._remaining(action))
        limit = TURN_SPEED * elapsed
        turn = max(-limit, min(limit, self.left))
        self.left -= turn
        # Разворот от врага: пока он почти перед нами, вперёд не идём.
        return Command(frozenset() if abs(self.left) > 60 else self.hold[action.do], None, turn)
