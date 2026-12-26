"""Что бот знает об игре. Без ввода-вывода: время всегда приходит снаружи."""
from dataclasses import dataclass, replace
from enum import Enum


class Scene(Enum):
    PLAY = "play"          # обычный вид от первого лица
    HIDING = "hiding"      # вид из укрытия
    WATCH = "watch"        # карта или камеры на весь экран
    GAMEOVER = "gameover"
    OTHER = "other"        # пауза, загрузка, помехи, чёрный экран


class Side(Enum):
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


@dataclass(frozen=True)
class Threat:
    side: Side
    near: bool


@dataclass(frozen=True)
class View:
    """Ответ Gemini на один кадр. taken_at: когда снят кадр, а не когда пришёл ответ."""
    taken_at: float
    scene: Scene
    threat: Threat | None = None
    open_side: Side | None = Side.CENTER   # куда свободен проход, None: никуда
    objective: str | None = None    # текст задания, если он виден на экране
    aim: float | None = None        # градусы вправо от середины кадра: точка, куда идти. Точнее, чем open_side
    place: int | None = None        # номер ориентира из описания уровня
    tab: str | None = None          # открытая вкладка Faz-Watch: cameras, map, tasks, messages


@dataclass(frozen=True)
class Reflex:
    """Локальная проверка каждого кадра (OpenCV)."""
    at: float
    playing: bool = True                # False: меню, камеры, помехи, чёрный экран
    hide_prompt: bool = False           # на экране подсказка «Спрятаться»
    use_since: float | None = None      # когда появилась подсказка с клавишей действия (не «Спрятаться»)
    stuck_since: float | None = None    # момент события «упёрлись»; новое событие = новое время
    exit_prompt: bool = False           # видна подсказка выхода: мы точно в укрытии


THREAT_MEMORY = 8.0    # с: столько помним угрозу после последнего наблюдения
HIDING_VIEWS = 2       # столько ответов «в укрытии» подряд нужно: один бывает ошибкой у тёмной стены
EXIT_GONE = 1.0        # с: столько подсказки выхода не видно, чтобы считать, что мы вышли
PROMPT_MEMORY = 15.0   # с: в укрытие верим, только если недавно видели подсказку «Спрятаться»
LEFT_HIDING_VIEWS = 2  # столько обычных кадров подряд нужно, чтобы поверить, что мы вышли


@dataclass(frozen=True)
class BotState:
    view: View | None = None
    reflex: Reflex | None = None
    threat: Threat | None = None
    threat_at: float | None = None
    threat_confirmed: bool = False      # близко или замечена дважды за THREAT_MEMORY
    hidden_since: float | None = None
    prompt_at: float | None = None      # когда последний раз видели «Спрятаться»
    exit_at: float | None = None        # когда последний раз видели подсказку выхода, None: мы не внутри
    hiding_views: int = 0               # кадров из укрытия подряд
    exit_known: bool = False            # OpenCV умеет узнавать укрытие сам, тогда Gemini об этом не верим
    other_views: int = 0                # ответов «не игра» подряд
    play_views: int = 0                 # обычных кадров подряд
    calm_views: int = 0                 # игровых кадров подряд без угрозы
    used_at: float | None = None        # когда последний раз нажали клавишу действия
    objective: str | None = None        # переживает конец игры: задание то же
    watch_at: float | None = None       # когда последний раз видели Faz-Watch
    places: tuple = ()                  # пройденные ориентиры по порядку, без повторов подряд

    @property
    def hidden(self) -> bool:
        return self.hidden_since is not None

    def threat_active(self, now: float) -> bool:
        return self.threat_at is not None and now - self.threat_at <= THREAT_MEMORY

    def see(self, view: View) -> "BotState":
        """Учесть ответ Gemini. Ответ, снятый не позже уже учтённого, отбрасывается."""
        if self.view and view.taken_at <= self.view.taken_at:
            return self
        self = replace(self, objective=view.objective or self.objective,
                       other_views=self.other_views + 1 if view.scene is Scene.OTHER else 0)
        if view.scene is Scene.GAMEOVER:
            return BotState(view=view, exit_known=self.exit_known, reflex=self.reflex, objective=self.objective, watch_at=self.watch_at)
        if view.scene is Scene.WATCH:
            self = replace(self, watch_at=view.taken_at)
        if view.scene in (Scene.WATCH, Scene.OTHER):   # игрового мира не видно, знания о нём не меняем
            return replace(self, view=view)
        if view.scene is Scene.HIDING and not self.hidden and (self.exit_known or not self.hiding_views) and (
                self.exit_known or self.prompt_at is None or view.taken_at - self.prompt_at > PROMPT_MEMORY):
            view = replace(view, scene=Scene.PLAY)   # Gemini принимает за укрытие любую стену вплотную

        sure = self.view is not None and self.view.place == view.place      # один ответ бывает выдумкой
        if view.place and sure and view.place != (self.places or (None,))[-1]:
            self = replace(self, places=(*self.places, view.place)[-6:])
        play_views = self.play_views + 1 if view.scene is Scene.PLAY else 0
        hiding_views = self.hiding_views + 1 if view.scene is Scene.HIDING else 0
        hidden_since = self.hidden_since
        if hiding_views >= HIDING_VIEWS and hidden_since is None:
            hidden_since = view.taken_at
        elif play_views >= LEFT_HIDING_VIEWS and self.exit_at is None:
            hidden_since = None
        state = replace(self, view=view, play_views=play_views, hiding_views=hiding_views, hidden_since=hidden_since)

        if view.threat is None:
            return replace(state, calm_views=self.calm_views + 1)
        still_active = self.threat_active(view.taken_at)
        return replace(state, threat=view.threat, threat_at=view.taken_at, calm_views=0,
                       threat_confirmed=view.threat.near or still_active)

    def sense(self, reflex: Reflex) -> "BotState":
        """Учесть локальную проверку кадра."""
        if self.reflex and reflex.at <= self.reflex.at:
            return self
        if reflex.exit_prompt:
            since = self.hidden_since if self.hidden else reflex.at
            self = replace(self, exit_at=reflex.at, hidden_since=since)
        elif reflex.playing and self.exit_at is not None and reflex.at - self.exit_at > EXIT_GONE:
            self = replace(self, exit_at=None, hidden_since=None)      # подсказка пропала: вышли
        return replace(self, reflex=reflex, prompt_at=reflex.at if reflex.hide_prompt else self.prompt_at)
