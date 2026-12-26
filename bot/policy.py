"""Что делать: BotState -> Action. Чистая функция, её можно вызывать каждый кадр."""
from dataclasses import dataclass
from enum import Enum

from .state import BotState, Scene, Side

VIEW_FRESH = 10.0     # с: старше этого ответу Gemini не верим (два пропущенных запроса)
REFLEX_FRESH = 0.5    # с: то же для локальной проверки
HIDE_AT_LEAST = 12.0  # с: столько сидим после входа и после последней угрозы
OTHER_VIEWS = 3       # столько ответов «не игра» подряд терпим, потом осматриваемся
USE_STEADY = 0.4      # с: «Спрятаться» проявляется плавно, значок клавиши виден раньше слова
USE_EVERY = 20.0      # с: не чаще, иначе бот не отойдёт от одной и той же кнопки
CALM_VIEWS = 2        # и столько спокойных кадров подряд нужно, чтобы выйти
WATCH_CALM_VIEWS = 3  # столько спокойных кадров нужно, чтобы открыть часы
WATCH_EVERY = 120.0   # с: не чаще, если задание прочитать не удалось


class Do(Enum):
    WAIT = "wait"                  # стоять, ничего не нажимать
    EXPLORE = "explore"            # идти вперёд
    SCAN = "scan"                  # упёрлись: осмотреться вокруг (scan.py) и выбрать путь
    BACK_OFF = "back_off"          # уходить шагом: угроза одна, далеко, не подтверждена
    FLEE = "flee"                  # бежать
    HIDE = "hide"                  # нажать «Спрятаться»
    LEAVE_HIDING = "leave_hiding"
    USE = "use"                    # кнопка, щиток, дверь: нажать клавишу действия
    OPEN_WATCH = "open_watch"      # посмотреть задание в Faz-Watch
    CLOSE_WATCH = "close_watch"
    RETRY = "retry"                # «Повторить попытку»


TAPS = {Do.HIDE, Do.USE, Do.LEAVE_HIDING, Do.OPEN_WATCH, Do.CLOSE_WATCH, Do.RETRY}   # одно нажатие, остальное движение


class Turn(Enum):
    NONE = "none"
    LEFT = "left"
    RIGHT = "right"
    AROUND = "around"


@dataclass(frozen=True)
class Action:
    """basis: время события, на которое это реакция.

    Поворот и нажатие выполняются один раз на каждую новую пару (do, basis),
    движение продолжается, пока действие не сменится. Иначе бот крутился бы на месте.
    """
    do: Do
    turn: Turn = Turn.NONE
    basis: float | None = None
    degrees: float | None = None   # точный поворот вместо turn


AWAY = {Side.LEFT: Turn.RIGHT, Side.RIGHT: Turn.LEFT, Side.CENTER: Turn.AROUND}
TOWARD = {Side.LEFT: Turn.LEFT, Side.RIGHT: Turn.RIGHT, Side.CENTER: Turn.NONE}


def decide(state: BotState, now: float, skills=frozenset(Do)) -> Action:
    """skills: какие нажатия есть в этой игре. Лишнее решение заменяется ожиданием."""
    action = _decide(state, now, skills)
    return Action(Do.WAIT) if action.do in TAPS and action.do not in skills else action


def _decide(state: BotState, now: float, skills) -> Action:
    view = state.view
    if view is None or now - view.taken_at > VIEW_FRESH:
        return Action(Do.WAIT)   # ослепли: в укрытии остаёмся, снаружи не идём вслепую
    if view.scene is Scene.GAMEOVER:
        return Action(Do.RETRY, basis=view.taken_at)
    if view.scene is Scene.WATCH:
        return Action(Do.CLOSE_WATCH, basis=view.taken_at)
    if view.scene is Scene.OTHER:           # загрузка короткая. Долго «не игра»: скорее всего, тёмная стена вплотную
        return Action(Do.SCAN, basis=view.taken_at) if state.other_views >= OTHER_VIEWS else Action(Do.WAIT)
    reflex = state.reflex if state.reflex and now - state.reflex.at <= REFLEX_FRESH else None
    if reflex and not reflex.playing and state.play_views < 2:   # два ответа «игра» подряд важнее: бывает просто темно
        return Action(Do.WAIT)   # экран уже сменился, а Gemini об этом ещё не сказал
    if state.hidden:
        return _in_hiding(state, now)

    if view.scene is Scene.HIDING:
        return Action(Do.WAIT)   # похоже на укрытие, ждём второго такого ответа

    stuck_since = reflex.stuck_since if reflex else None

    threat = state.threat_active(now)
    if (Do.USE in skills and reflex and reflex.use_since is not None and reflex.at - reflex.use_since >= USE_STEADY and not (threat and state.threat.near)
            and (state.used_at is None or now - state.used_at >= USE_EVERY)):
        return Action(Do.USE, basis=reflex.at)
    if threat:
        if Do.HIDE in skills and reflex and reflex.hide_prompt:
            return Action(Do.HIDE, basis=reflex.at)
        do = Do.FLEE if state.threat_confirmed else Do.BACK_OFF
        if stuck_since is not None and stuck_since > state.threat_at:
            return Action(do, Turn.RIGHT, stuck_since)
        return Action(do, AWAY[state.threat.side], state.threat_at)

    if stuck_since is not None and stuck_since > view.taken_at:
        return Action(Do.SCAN, basis=stuck_since)
    if view.open_side is None:
        return Action(Do.SCAN, basis=view.taken_at)
    if (Do.OPEN_WATCH in skills and state.objective is None and state.calm_views >= WATCH_CALM_VIEWS
            and (state.watch_at is None or now - state.watch_at >= WATCH_EVERY)):
        return Action(Do.OPEN_WATCH, basis=view.taken_at)
    return Action(Do.EXPLORE, TOWARD[view.open_side], view.taken_at, view.aim)


def _in_hiding(state: BotState, now: float) -> Action:
    quiet_since = max(state.hidden_since, state.threat_at or state.hidden_since)
    if now - quiet_since >= HIDE_AT_LEAST and state.calm_views >= CALM_VIEWS:
        return Action(Do.LEAVE_HIDING, basis=state.view.taken_at)
    return Action(Do.WAIT)
