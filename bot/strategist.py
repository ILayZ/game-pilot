"""Кадр -> Gemini -> View. Любая ошибка возвращается как Look без view, исключений наружу нет."""
import base64, io, json, math, os, time, urllib.error, urllib.request
from dataclasses import dataclass

from PIL import ImageStat

from .state import Scene, Side, Threat, View

URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]   # бесплатно 500 запросов в сутки на каждую
SCAN_MODEL = "gemini-robotics-er-2-preview"   # лучше указывает точки, но всего несколько запросов в минуту: только для обзоров
spent = set()                    # у кого суточный лимит кончился
WIDTH = 640
BRIGHT = 45            # до такой средней яркости осветляем тёмные кадры
TABS = {"cameras", "map", "tasks", "messages"}
GOAL = "\n\nThe player's current objective: {}. If the way towards it is visible, use it for \"open\"."

POINT = '''

Add two more keys to the JSON.
"point": [y, x], normalized to 0-1000: the spot in the image the player should walk to next (floor, doorway or door). Never a wall, machine or furniture that is close. null if there is nothing to walk to.
"place": the number of the landmark from the level guide where the player is now, null if unsure or there is no guide.'''
PASSED = "\nLandmarks passed so far, oldest first: {}. Do not go back to the earlier ones."


def angle(x: float, fov: float) -> float:
    """x: 0-1000 поперёк кадра -> градусы вправо от середины."""
    return math.degrees(math.atan((x / 500 - 1) * math.tan(math.radians(fov / 2))))


@dataclass(frozen=True)
class Look:
    seconds: float
    view: View | None = None
    raw: str = ""
    error: str | None = None


def encode(image, width=WIDTH) -> str:
    """PIL-картинка (только игровое изображение, без рамки окна) -> data URL."""
    image = image.convert("RGB").resize((width, round(image.height * width / image.width)))
    gain = min(3.0, BRIGHT / max(1.0, ImageStat.Stat(image.convert("L")).mean[0]))
    if gain > 1.3:                                   # почти чёрный кадр осветляем
        image = image.point(lambda v: min(255, int(v * gain)))
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _aim(point, fov):
    if not isinstance(point, list) or len(point) < 2 or not all(type(v) in (int, float) and 0 <= v <= 1000 for v in point[:2]):
        return None
    return angle(point[1], fov)


def parse(text: str, taken_at: float, fov: float = 90.0) -> View:
    """ValueError, если ответ не соответствует формату: угадывать за модель нельзя."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"ожидался объект JSON: {text[:100]}")
    scene = Scene(data.get("scene"))
    objective = data.get("objective")
    if objective is not None and not isinstance(objective, str):
        raise ValueError(f"objective не строка: {text[:100]}")
    objective = (objective or "").strip() or None
    if scene not in (Scene.PLAY, Scene.HIDING):
        tab = data.get("tab") if scene is Scene.WATCH and data.get("tab") in TABS else None
        return View(taken_at, scene, objective=objective, tab=tab)
    threat = None
    if data.get("threat") != "none":
        if not isinstance(data.get("near"), bool):
            raise ValueError(f"near не true/false: {text[:100]}")
        threat = Threat(Side(data.get("threat")), data["near"])
    way = None if data.get("open") == "none" else Side(data.get("open"))
    aim = _aim(data.get("point"), fov)
    if aim is not None and way is None:
        way = Side.CENTER            # точка надёжнее: раз она есть, путь есть
    elif "point" in data and data["point"] is None:
        way = None
    place = data.get("place") if type(data.get("place")) is int else None
    return View(taken_at, scene, threat, way, objective, aim, place)


def _post(body: dict, timeout: float) -> str:
    request = urllib.request.Request(URL, json.dumps(body).encode(), {
        "Content-Type": "application/json", "User-Agent": "vlm-bench/0.1",
        "Authorization": "Bearer " + os.environ["GEMINI_API_KEY"]})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)["choices"][0]["message"].get("content") or ""


class DailyLimit(Exception):
    """Суточный бесплатный лимит кончился у всех моделей."""


def model(prefer=None) -> str:
    if prefer and prefer not in spent:
        return prefer
    left = [m for m in MODELS if m not in spent]
    if not left:
        raise DailyLimit("суточный лимит кончился у всех моделей")
    return left[0]


def describe(e: Exception, used: str | None = None) -> str:
    """Текст ошибки. Заодно запоминает модель, у которой кончился суточный лимит."""
    if not isinstance(e, urllib.error.HTTPError):
        return repr(e)[:200]
    body = e.read().decode(errors="replace")
    if e.code == 429 and "PerDay" in body and used:
        spent.add(used)
        return f"HTTP 429 суточный лимит {used}"
    quota = next((w for w in body.replace('"', ' ').split() if w.startswith("Generate")), "")
    return f"HTTP {e.code} {quota} {' '.join(body.split())[:200]}"


def ask(image, text: str, max_tokens: int = 250, timeout: float = 5.0, post=_post, use: str | None = None) -> str:
    body = {"model": use or model(), "max_tokens": max_tokens, "reasoning_effort": "none",
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": image}}]}]}
    return post(body, timeout)


def look(image, taken_at: float, prompt: str, objective: str | None = None, timeout: float = 5.0, post=_post,
         fov: float = 90.0, places=()) -> Look:
    text = prompt + (GOAL.format(objective) if objective else "") + (PASSED.format(", ".join(map(str, places))) if places else "") + POINT
    start, raw, use = time.perf_counter(), "", None
    try:
        use = model()
        raw = ask(encode(image), text, timeout=timeout, post=post, use=use)
        seconds = time.perf_counter() - start
        return Look(seconds, parse(raw, taken_at, fov), raw)
    except Exception as e:   # сеть, таймаут, неожиданный ответ: бот продолжает со старым View
        error = describe(e, use)
    return Look(time.perf_counter() - start, None, raw, error)
