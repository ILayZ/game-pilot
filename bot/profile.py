"""Всё, чем одна игра отличается от другой. Остальной код бота об играх не знает."""
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Callable

from .policy import Do

GAMES = Path(__file__).with_name("games")
STREAM = "streaming_client.exe"      # Steam Remote Play


@dataclass(frozen=True)
class Profile:
    name: str
    processes: tuple[str, ...]              # чьё окно можно трогать
    title: str                              # часть заголовка окна, строчными буквами
    prompt: str                             # вопрос для Gemini, формат ответа общий (strategist.parse)
    run: frozenset = frozenset({"w", "shift"})   # клавиши бега
    taps: dict = field(default_factory=dict)     # Do -> клавиша. Чего здесь нет, того бот в этой игре не делает
    press: dict = field(default_factory=dict)    # клавиша -> сколько секунд держать, если короткого нажатия мало
    counts_per_degree: float = 10.75        # чувствительность мыши, подобрать: play.py --turn-test
    hide_template: Path | None = None       # картинка подсказки «Спрятаться» на кадре 1152x720
    hide_area: tuple | None = None          # x0, y0, x1, y1: где её искать
    use_template: Path | None = None        # значок клавиши в подсказках «Нажать E», тот же кадр
    use_area: tuple | None = None
    exit_template: Path | None = None       # подсказка выхода, которая видна всё время, пока мы в укрытии
    exit_area: tuple | None = None
    pause_template: Path | None = None      # заголовок меню паузы
    pause_area: tuple | None = None
    over_template: Path | None = None       # надпись на экране проигрыша
    over_area: tuple | None = None
    done_template: Path | None = None       # надпись, которой игра отвечает на сработавшую кнопку: штрихи (TOPHAT 7x7) на кадре 576x360
    done_area: tuple | None = None          # где она появляется
    done_corner: tuple | None = None        # куда потом уезжает
    fov: float = 90.0                       # угол обзора по горизонтали, градусы (FNAF измерен: 90)
    overlay: tuple = ()                     # доли кадра (x0, y0, x1, y1), которые не часть мира: руки, надписи
    hint: tuple | None = None               # доли кадра: где игра пишет подсказку «нажмите E»
    messages: tuple = ()                    # доли кадра: где всплывают надписи поверх игры (на чёрном экране это не приметы)
    hide: Callable | None = None            # серый кадр -> маска врага вплотную или None: по нему место не узнаём
    menu_bar: tuple | None = None           # BGR верхней полосы полноэкранного меню
    enemies_model: Path | None = None       # сеть, которая находит врагов (bot/enemies.py), и имена её классов
    enemies: tuple = ()
    chasers: tuple = ()                     # от кого убегать, если стоит впереди
    required_argument: str | None = None    # без этого параметра запуска игры бот не работает
    tested: bool = False                    # проверен ли профиль вживую
    watch_camera_tab: tuple[float, float] | None = None  # доли клиентской области, вкладка камер
    shelter_cameras: tuple[tuple[float, float], ...] = ()  # до трёх точек на мини-карте


def names():
    return sorted(p.stem for p in GAMES.glob("*.py") if p.stem != "__init__")


def load(name: str) -> Profile:
    if name not in names():
        raise SystemExit(f"Нет профиля {name}. Есть: {', '.join(names())}")
    return import_module(f"bot.games.{name}").PROFILE


def prompt(game: str, view: str, threats: str, not_threats: str) -> str:
    """Вопрос для игры без укрытий и часов."""
    return f"""Screenshot from the {view} game {game}.
Reply with JSON only: {{"scene": "...", "threat": "...", "near": true or false, "open": "...", "objective": "..."}}

scene:
- "play": ordinary {view} view of the game world
- "gameover": death or defeat screen
- "other": menu, map, inventory, dialogue, cutscene, loading screen, black screen

threat: where the closest enemy stands: "left", "center" or "right" third of the image, "none" if there is none.
Enemies: {threats}
Not threats: {not_threats}
near: true if the threat is within a few steps, otherwise false.
open: which third of the image has the clearest walkable way forward: "left", "center" or "right"; "none" if a wall or object right in front blocks the whole view.
objective: the current objective, copied exactly, if its text is on screen. Otherwise null. Subtitles are not objectives."""
