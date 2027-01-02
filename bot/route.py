"""Маршрут «показал один раз, бот повторяет»: опорные кадры и сверка с ними через OpenCV, без сети.

Папка маршрута: route.json (узлы по порядку) и NNNN.jpg (серые кадры 576x360).
Узел: какие клавиши держали, куда смотрела камера (градусы от начала), что нажали.
"""
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .motor import Command

SIZE = (576, 360)
STEP = 0.2             # с: между узлами показа
AHEAD, BEHIND = 7, 3   # узлов вокруг ожидаемого места сверяем
ENOUGH = 14            # столько согласованных точек: место узнано
STALL = 1.5            # с: столько место может не продвигаться, потом назад не откатываем
LOOKAHEAD = 2          # узлов: на какой кадр наводимся
SEARCH_AFTER = 1.6     # с без узнавания: стоим и ищем себя, поворачиваясь (например, враг развернул камеру)
SEARCH_STEP, SEARCH_WAIT, SEARCH_TURNS = 40, 0.3, 18   # градусы, с на картинку, шагов до сдачи
BACK_OFF = 0.8         # с: перед поиском и после полного круга отходим назад (часто стоим вплотную к стене)
RECOVERY_MARGIN = 32    # узлы: ошибка оценки возможна в обе стороны
RECOVERY_BATCH = 12     # не больше стольких сравнений за такт
RECOVERY_LIMIT = 32.0   # с после последнего периода тишины
RECOVERY_STRONG = 24    # сильная привязка без подтверждения (не меняет ENOUGH)
PROBE_TURN = 15.0       # небольшой взгляд с иной точкой обзора
PROBE_NODES = 3         # второй ракурс должен указывать на то же место
PROBE_ERROR = 8.0      # допустимая ошибка угла второго ракурса
RECOVERY_RELOCK = 3.0  # с: не выбрасываем область сразу после привязки
SEARCH_LIMIT = 30.0   # с на обычный поиск, включая повторные попытки
SEARCH_SPAN = 14       # узлов в обе стороны
WANDERS = 5            # не нашли дорогу: столько раз переходим на новое место и ищем оттуда. 0: сдаёмся сразу
WANDER_RUN = 2.0       # с: столько идём туда, где вид открытее
WANDER_WIDER = 30      # узлов: на столько в обе стороны шире ищем с каждого нового места
TURN_SPEED = 300       # градусов в секунду
TURN_ACCEL = 900       # градусов/с²: плавный режим, только обычный ход
BLACK = 8              # яркость: темнее этого не видно ничего
BLACK_WAIT = 4.0       # с
DARK = 3               # медиана яркости узла: показан в темноте
LIT = 8                # медиана яркости экрана: точно не темно
DARK_WAIT = 2.5        # с: показ идёт в темноту, а у нас ещё светло: столько идём дальше, не считая узлы
SHARP = 15             # градусы: круче этого поворачиваем стоя
SMOOTH_WALK = 20       # то же для плавного хода: на показанном маршруте углы срезает не сильнее обычного
STILL = 0.8            # с
MOTIONLESS = 2.0       # пикселей остаётся после вычета поворота камеры: меньше значит, что стоим
DODGE = (1, .4), (1, .8), (-1, 1.6), (-1, .8)   # застряли, хотя место узнаём: обходим препятствие вбок
DODGE_NEAR = 5         # узлов: это то же препятствие
AROUND = (1, .8), (1, .8), (-1, 1.6), (-1, .8)     # ходим по кругу: каждый возврат добавляет шаг в сторону
SLIP = 4, 20           # узлов: очнулись настолько позади, значит вперёд шёл только счётчик. Дальше 20: просто обознались
SHORT = 0.85           # масштаб: мельче значит, что до узла ещё не дошли
CLOSER = 0.06          # на столько (логарифм масштаба) вид приближается за один узел бега
OVER = 0.04            # лишнего приближения (логарифм масштаба) у поворота: проскочили
SHORT_WAIT = 2.0       # с: столько доходим, не считая узлы
MASKS = 1              # поменяли HINT_MARGIN или маску лица в профиле: увеличьте, иначе в cache.npz останутся старые приметы
HINT_MARGIN = 6        # пикселей вокруг подсказки: примета у её края тоже описывает буквы
FEW = 250              # точек: меньше значит, что кадр тёмный
PROMPT = 0.6           # сходство подсказки («Нажать E») с показанной: она на экране
TAP_NEAR = 8           # узлов до нажатия: с этого места ждём подсказку
TAP_TURN = 60          # градусов: показанный поворот к кнопке ещё впереди, нажимать рано
TAP_WAIT = 8.0         # с: столько подбираемся к кнопке, потом жмём вслепую
REACH_BACK = 1.2       # с: у кнопки, а её не видно: пятимся
LOOK, LOOK_STEP = (30, 55, -30, -55, 0), 0.6     # градусы от показанного курса, с на каждый взгляд
SIDE_AHEAD = 5         # узлов: по кадру на столько вперёд судим, не снесло ли вбок
SIDE_FROM, SIDE_TO = 5, 70    # градусы: меньше не поправляем, больше не верим
BLIND_RUN = 0.6       # с: короткий рывок от врага, если обратный путь неизвестен
CONFIRM = 2.5          # с после нажатия: столько ждём, что игра на него ответит (по записям до 1.1)
AIM_NODES, AIM_STEP = 3, 30     # узлов до кнопки, по которым её узнаём; градусы между взглядами, когда нажали мимо
TRIES = 3              # полных нажатий без ответа: дальше маршрут не идём
FLEE, CALM = 4.5, 5.0    # с: от врага бежим назад по пути, потом стоим лицом к нему и ждём
GAIN = 6.0             # доля ошибки курса, исправляемая за секунду


@dataclass
class Node:
    hold: frozenset
    heading: float
    tap: str | None = None
    image: np.ndarray | None = None
    features: tuple | None = None
    side: float | None = None    # градусы: где от этого узла место узла SIDE_AHEAD дальше (0: прямо по взгляду)
    after: float = 0.0     # с от начала маршрута: раньше не проходить (например, мимо идёт охранник)

    @property
    def dark(self):
        return self.image is not None and float(np.median(self.image)) < DARK


@dataclass(frozen=True)
class Fix:
    node: int
    points: int
    error: float       # градусы: на сколько повернуть вправо, чтобы смотреть как в узле
    scale: float       # больше 1: мы ближе, чем был узел


def small(image):
    return cv2.cvtColor(cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


class Matcher:
    def __init__(self, fov=90.0, ignore=(), messages=(), hint=None, hide=None, cover=True):
        self.where = hint                        # доли кадра: где игра пишет подсказку к нажатию
        self.cover = cover                       # False: как раньше, надпись и лицо тоже приметы (для сравнения)
        self.hide = hide if cover else None      # серый кадр -> маска того, что не часть мира (лицо врага вплотную), или None
        self.sift, self.clahe = cv2.SIFT_create(500, contrastThreshold=0.015), cv2.createCLAHE(3.0, (8, 8))
        self.keen = cv2.SIFT_create(1500, contrastThreshold=0.006)
        self.match, self.focal = cv2.BFMatcher(cv2.NORM_L2), SIZE[0] / 2 / np.tan(np.radians(fov / 2))
        self.mask = np.full(SIZE[::-1], 255, np.uint8)
        for x0, y0, x1, y1 in ignore:            # доли кадра: руки, полоски, часы
            self.mask[int(y0 * SIZE[1]):int(y1 * SIZE[1]), int(x0 * SIZE[0]):int(x1 * SIZE[0])] = 0

        self.world = self.mask.copy()            # то же и без всплывающих надписей
        for x0, y0, x1, y1 in messages:
            self.world[int(y0 * SIZE[1]):int(y1 * SIZE[1]), int(x0 * SIZE[0]):int(x1 * SIZE[0])] = 0

        kind = self.mask.tobytes() + self.world.tobytes() + repr((MASKS, HINT_MARGIN, hint) if cover else None).encode() + getattr(self.hide, "__qualname__", "").encode()
        self.version = hashlib.md5(kind).hexdigest()[:8]    # другие маски: приметы из cache.npz не годятся

    def features(self, gray):
        if np.percentile(gray[self.world > 0], 99.5) < BLACK:       # видна только надпись: узнавать нечего
            return np.zeros((0, 2), np.float32), None
        image, mask = self.clahe.apply(gray), self.mask
        if self.cover and self.prompts(gray):    # надпись одна и та же в любом месте
            x0, y0, x1, y1 = (int(v * SIZE[i % 2]) for i, v in enumerate(self.where))
            mask = mask.copy()
            mask[max(0, y0 - HINT_MARGIN):y1 + HINT_MARGIN, max(0, x0 - HINT_MARGIN):x1 + HINT_MARGIN] = 0
        hidden = self.hide(gray) if self.hide else None
        if hidden is not None:
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(hidden))
        points, descriptors = self.sift.detectAndCompute(image, mask)
        if len(points) < FEW:                    # темно: берём и слабые приметы
            points, descriptors = self.keen.detectAndCompute(image, mask)
        return np.float32([p.pt for p in points]).reshape(-1, 2), descriptors

    def _text(self, gray, margin=0):
        x0, y0, x1, y1 = (int(v * SIZE[i % 2]) for i, v in enumerate(self.where))
        area = gray[y0 - margin:y1 + margin, x0 - margin:x1 + margin]
        return cv2.threshold(cv2.morphologyEx(area, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8)), 70, 255, cv2.THRESH_TOZERO)[1]

    def prompts(self, image):
        """На кадре показа есть подсказка?"""
        return self.where is not None and 0.02 < np.mean(self._text(image) > 0) < 0.4

    def prompted(self, gray, image):
        """Видна ли сейчас та же подсказка, что на кадре показа."""
        text = self._text(gray, 4)
        return text.any() and float(cv2.matchTemplate(text, self._text(image), cv2.TM_CCOEFF_NORMED).max()) > PROMPT

    def pairs(self, now, node, least=8):
        """Одинаковые точки: (на кадре узла, на нашем) или None."""
        (p, d), (q, e) = now, node
        if d is None or e is None or len(p) < 8 or len(q) < 8:
            return None
        pairs = [m[0] for m in self.match.knnMatch(e, d, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(pairs) < least:
            return None
        return q[[m.queryIdx for m in pairs]], p[[m.trainIdx for m in pairs]]

    def bearing(self, now, node):
        """Где стояла камера узла: градусы вправо от нашего взгляда (по параллаксу) или None."""
        found = self.pairs(now, node, 18)
        if not found or np.median(np.linalg.norm(found[0] - found[1], axis=1)) < 5:    # почти то же место: направления нет
            return None
        a, b = found
        k = np.array([[self.focal, 0, SIZE[0] / 2], [0, self.focal, SIZE[1] / 2], [0, 0, 1]])
        essential, mask = cv2.findEssentialMat(a, b, k, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        if essential is None or essential.shape != (3, 3):
            return None
        good, _, t, _ = cv2.recoverPose(essential, a, b, k, mask=mask)
        if good < 18 or abs(t[1, 0]) > 0.25:             # камера ходит по полу, вверх-вниз не бывает
            return None
        return float(np.degrees(np.arctan2(t[0, 0], t[2, 0])))

    def compare(self, now, node):
        """(точек, градусы, масштаб) или None."""
        found = self.pairs(now, node)
        if not found:
            return None
        a, b = found
        # точки -> углы: поворот камеры становится сдвигом
        ax, bx = (np.degrees(np.arctan((v[:, 0] - SIZE[0] / 2) / self.focal)) for v in (a, b))
        moved, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=6)
        if moved is None:
            return None
        good = inliers.ravel().astype(bool)
        scale = float(np.hypot(moved[0, 0], moved[1, 0]))
        if good.sum() < 8 or not 0.4 < scale < 2.5 or abs(moved[1, 0]) > 0.25 * scale:
            return None
        return int(good.sum()), float(np.median(bx[good] - ax[good])), scale


class Route:
    def __init__(self, folder, matcher):
        self.folder, self.matcher = Path(folder), matcher
        if (self.folder / "graph.json").exists():
            from .route_graph import GraphError
            raise GraphError("graph: use the graph loader; refusing to play as a linear route")
        self.nodes, cache, new = [], self.folder / "cache.npz", {}
        dodges = self.folder / "dodges.json"
        self.dodged = json.loads(dodges.read_text(encoding="utf-8")) if dodges.exists() else {}
        try:
            known = dict(np.load(cache))         # точки и стороны узлов: по содержимому кадра
        except (OSError, ValueError):
            known = {}
        def remember(key, make):
            new[key] = known[key] if key in known else make()
            return new[key]
        keys = []
        route_json = (self.folder / "route.json").read_bytes()
        for i, n in enumerate(json.loads(route_json)):
            raw = np.fromfile(self.folder / f"{i:04d}.jpg", np.uint8)
            keys.append(hashlib.md5(raw).hexdigest())
            image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
            made = []
            def part(j):
                made.extend(made or matcher.features(image))
                return np.float32(made[j]) if made[j] is not None else np.zeros((0, 128), np.float32)
            points, descriptors = remember(f"{keys[-1]}{matcher.version}p", lambda: part(0)), remember(f"{keys[-1]}{matcher.version}d", lambda: part(1))
            self.nodes.append(Node(frozenset(n["hold"]), n["heading"], n.get("tap"), image, (points, descriptors if len(descriptors) else None), after=n.get("after", 0.0)))

        # Bind runtime shelter memory to this exact taught route and frames.
        self.signature = hashlib.sha256(route_json + b"".join(k.encode("ascii") for k in keys)).hexdigest()
        for i, n in enumerate(self.nodes[:-SIDE_AHEAD]):
            side = float(remember(f"{keys[i]}{keys[i + SIDE_AHEAD]}{matcher.version}", lambda: np.float32(
                np.nan if (b := matcher.bearing(n.features, self.nodes[i + SIDE_AHEAD].features)) is None else b)))
            n.side = None if np.isnan(side) else side
        if not new.keys() <= known.keys():       # приметы с другими масками на тех же кадрах храним: в серии варианты чередуются. Ключи без версии (33 и 64 знака) старые
            np.savez(cache, **({k: v for k, v in known.items() if k[:32] in keys and len(k) not in (33, 64)} | new))

    def known_dodge(self, place):
        """С какой стороны обошли препятствие в прошлые прогоны: 1 вправо, -1 влево, None не знаем."""
        near = min(self.dodged, key=lambda k: abs(int(k) - place), default=None)
        return self.dodged[near] if near is not None and abs(int(near) - place) <= DODGE_NEAR else None

    def learn(self, place, key):
        """Препятствие обошли клавишей key: запомнить для следующих прогонов."""
        self.dodged = {k: v for k, v in self.dodged.items() if abs(int(k) - place) > DODGE_NEAR}
        self.dodged[str(int(place))] = 1 if key == "d" else -1
        (self.folder / "dodges.json").write_text(json.dumps(self.dodged), encoding="utf-8")

    def drift(self, node):
        """Градусы: насколько правее, чем при показе, лежит дальнейший путь. None: не видно."""
        if node + SIDE_AHEAD >= len(self.nodes) or self.nodes[node].side is None:
            return None
        here = self.matcher.bearing(self.now, self.nodes[node + SIDE_AHEAD].features)
        return None if here is None else (here - self.nodes[node].side + 180) % 360 - 180

    @staticmethod
    def save(folder, nodes):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for i, n in enumerate(nodes):
            cv2.imencode(".jpg", n.image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(folder / f"{i:04d}.jpg")
        (folder / "route.json").write_text(json.dumps(
            [{"hold": sorted(n.hold), "heading": round(n.heading, 2), "tap": n.tap, **({"after": n.after} if n.after else {})} for n in nodes]), encoding="utf-8")

    def locate(self, gray, around=None, behind=BEHIND, ahead=AHEAD) -> Fix | None:
        """Где мы. around=None: искать по всему маршруту."""
        self.now = now = self.matcher.features(gray)
        span = range(len(self.nodes)) if around is None else range(
            max(0, int(around) - behind), min(len(self.nodes), int(around) + ahead + 1))
        return self.match(now, span)

    def match(self, now, span):
        found = [Fix(i, *r) for i in span if (r := self.matcher.compare(now, self.nodes[i].features))]
        return max((f for f in found if f.points >= ENOUGH), key=quality, default=None)


def parallax(old, new, focal):
    """Сдвиг точек в пикселях, который не объясняется поворотом камеры на месте (медиана)."""
    a, b = (np.c_[(np.float64(v).reshape(-1, 2) - np.array(SIZE) / 2) / focal, np.ones(len(v))] for v in (old, new))
    a, b = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (a, b))
    keep = np.ones(len(a), bool)
    for _ in range(6):                    # поворот по согласным точкам: движущийся враг не в счёт
        u, _, v = np.linalg.svd(a[keep].T @ b[keep])
        turn = v.T @ np.diag([1, 1, np.linalg.det(v.T @ u.T)]) @ u.T
        left = np.linalg.norm(a @ turn.T - b, axis=1) * focal
        keep = left <= 1.5 * np.median(left) + 1e-6
    return float(np.median(left))


def quality(fix):
    return fix.points * min(fix.scale, 1 / fix.scale) ** 2


def recovery_view(gray):
    return cv2.resize(gray, (48, 32), interpolation=cv2.INTER_AREA)


def view_changed(before, after):
    """Reject the same image, including a uniform change in brightness."""
    delta = after.astype(np.int16) - before
    return np.mean(np.abs(delta - np.median(delta)) > 4) >= .10


def wrap_angle(angle):
    return (angle + 180) % 360 - 180


@dataclass(frozen=True)
class RecoveryCandidate:
    fix: Fix
    view: np.ndarray
    heading: float

    def rejection(self, other, nodes):
        # The two estimated absolute camera headings must differ by the
        # actual commanded look, not merely by a similar match score.
        if other is None:
            return "no_match"
        if abs(other.fix.node - self.fix.node) > PROBE_NODES:
            return "different_place"
        turned = wrap_angle(other.heading - self.heading)
        if abs(turned) < PROBE_TURN - 1 or not view_changed(self.view, other.view):
            return "same_view"
        first = nodes[self.fix.node].heading - self.fix.error
        second = nodes[other.fix.node].heading - other.fix.error
        if abs(wrap_angle(second - first - turned)) > PROBE_ERROR:
            return "different_heading"
        return None


class Recovery:
    """Область поиска переживает повторную погоню, снимок и манёвр — нет."""
    def __init__(self, place, previous=None):
        self.low = min(place, previous.low) if previous else place
        self.high = max(place, previous.high) if previous else place
        self.previous = self.still = None
        self.side_until, self.side = 0., "a"
        self.features, self.best = None, None
        self.view_score, self.direction = -1., 0.
        self.views = []         # (открытость вида, курс камеры) за этот поиск
        self.wide = False       # ищем с нового места: никто не гонится
        self.wander_until = None    # до какого времени идём на новое место; 0: ещё поворачиваемся
        self.move_until = None
        self.span = None  # при обычном поиске сохраняем исходный радиус
        self.candidate, self.rejected = None, []
        self.view, self.scan_heading = None, None

    def observation(self, fix):
        return RecoveryCandidate(fix, self.view, self.scan_heading)

    def reject(self, observation):
        # Exclude this node for a visually equivalent viewpoint, not for the
        # entire corridor. It may be the right node in a genuinely new view.
        self.rejected.append(observation)

    def retreat(self, gray, now, dt, turning):
        """Считаем путь только за предыдущий шаг вперёд с изменением вида."""
        if now < self.side_until:
            return 0., self.side
        h, w = gray.shape
        small = cv2.resize(gray[h//6:3*h//4, w//8:7*w//8], (64, 40), interpolation=cv2.INTER_AREA)
        old, self.previous = self.previous, None if turning else small
        if turning or old is None:
            self.still = now
            return 0., None
        # Один движущийся значок и равномерный всплеск яркости не означают бег.
        delta = small.astype(np.int16) - old
        if np.mean(np.abs(delta - np.median(delta)) > 4) >= .10:
            self.still = now
            return dt / STEP, None
        if now - self.still >= .45:
            self.side = "d" if self.side == "a" else "a"
            self.side_until, self.previous = now + .55, None
            return 0., self.side
        return 0., None

    def observe_view(self, gray, heading):
        self.view, self.scan_heading = recovery_view(gray), heading
        self.excluded = {i for item in self.rejected if not view_changed(item.view, self.view)
                         for i in range(item.fix.node - PROBE_NODES, item.fix.node + PROBE_NODES + 1)}
        score = float(self.view[4:24, 6:42].reshape(4, 5, 6, 6).std(axis=(1, 3)).mean())
        self.views.append((score, heading))
        if score > self.view_score:
            self.view_score, self.direction = score, heading

    def scan(self, route, gray, stop, heading):
        """Одна неподвижная точка обзора, один SIFT, несколько тактов."""
        if self.features is None:
            self.index = max(0, int(self.low) - RECOVERY_MARGIN)
            self.end = min(stop + 1, len(route.nodes), int(self.high) + RECOVERY_MARGIN + 1)
            self.features = route.matcher.features(gray)
            self.best = None
            # Контраст в разных частях кадра — косвенный признак свободного обзора.
            self.observe_view(gray, heading)
        if self.features[1] is not None:
            end = min(self.index + RECOVERY_BATCH, self.end)
            span = range(self.index, end)
            if self.excluded:
                span = [i for i in span if i not in self.excluded]
            fix = route.match(self.features, span) if span else None
            if fix and (not self.best or quality(fix) > quality(self.best)):
                self.best = fix
            self.index = end
            if end < self.end:
                return False, None
        self.features = None
        return True, self.best


@dataclass
class RecoveryReturn:
    """A recent accepted fix; keep the old corridor in case it immediately disappears."""
    recovery: Recovery
    at: float
    seen: float
    place: float
    tap_from: int
    search: int
    heading_offset: float
    accepted: tuple


class InteractionHistory:
    """История одной попытки. Полное удержание клавиши не доказывает успех в игре."""
    def __init__(self, route):
        self.route = route
        self.pending = set()
        self.skipped = set()
        self.held = set()
        self.confirmed = set()  # игра ответила на нажатие
        self.tries = {}         # узел -> сколько раз додержали клавишу

    def needs_input(self, i):
        return bool(self.route.nodes[i].tap) and i not in self.held and i not in self.confirmed


END_TURN = 6.0  # градусы для проверки финиша с другого ракурса
END_NODES = round(SEARCH_AFTER / STEP) + 2      # столько узлов до финиша бот проходит по памяти, ни разу не узнав места


class Follower:
    """step(кадр, время) -> Command. done: дошли, lost: место не узнаём."""
    def __init__(self, route, press=None, start=None, history=None, success=None, initial_fix=None, smooth=False):
        if initial_fix:
            start = initial_fix.node if initial_fix.node < len(route.nodes) - END_NODES else None
        self.route, self.press = route, press or {}
        self.smooth, self.turn_velocity = smooth, 0.0
        self.smooth_suspended, self.turn_dt = False, 0.0
        self.success = success     # кадр -> видно ли, что нажатие сработало. None: игра этого не показывает
        self.check, self.failure = None, None     # (узел, до какого времени ждём ответа); почему дальше нельзя
        self.asked, self.shown, self.stale = None, 0, False     # чьего ответа ждём; надпись на прошлом кадре; была ещё до первого нажатия
        self.span = SEARCH_SPAN if start is not None else len(route.nodes)
        lost, start = start is None, start or 0
        self.place, self.at, self.heading = float(start), None, route.nodes[start].heading   # heading: наша оценка в системе маршрута
        self.seen_at, self.fix, self.done, self.lost = None, None, False, False
        self.known = int(start)    # последний узел, который действительно узнали, а не насчитали вслепую
        self.arrival = self.end_view = None
        self.history = history if history is not None and history.route is route else InteractionHistory(route)
        self._join(start)
        self.key, self.key_until = None, 0.0
        self.best, self.best_at = float(start), float("inf")
        self.key_node, self.off_route = None, False     # чьё нажатие держим; бежим, не зная места
        self.search, self.look_at, self.left = int(lost), 0.0, 0.0    # шагов поиска, когда смотреть, сколько довернуть
        self.dark_node, self.dark_at = -1, 0.0    # у какого узла и с какого времени ждём темноты
        self.slips, self.slip_node = 0, None     # сколько раз подряд очнулись позади одного и того же места
        self.began, self.dodges, self.dodge_place, self.dodge, self.dodge_until = None, 0, 0.0, "a", 0.0
        self.start = int(start)    # ожидания до места старта не наши
        self.floor = int(start)    # узел последнего сделанного крутого поворота
        self.raw, self.past, self.black_at = None, [], float("inf")
        self.short_node, self.short_at, self.short_for = -9, 0.0, 0.0     # до какого узла доходим и с какого времени
        self.reach_node, self.reach_at = -1, 0.0    # к какой кнопке подбираемся и с какого времени
        self.blind_tap, self.reach_seen = None, 0.0    # узел, где нажали без подсказки; когда кнопку видели
        self.aim, self.aimed = None, -1    # ищем кнопку после нажатия без ответа: [взглядов, осталось повернуть, когда смотреть, найдена]
        self.over_node, self.over_until, self.excess = -1, 0.0, 0.0     # поворот, который проскочили; до какого времени отходим
        self.drift = None          # градусы: насколько снесло влево (дальнейший путь правее)
        self.back = 0.0            # до какого времени пятимся
        self.recovery = self.relock = self.fallback = None
        self.recovery_events = []
        self.wanders, self.wander_from, self.wander_way, self.wander_events = 0, -1, None, []     # переходов подряд; узнанный узел перед ними; куда шли
        self.ordinary, self.search_events = None, []
        self.flee_until, self.fleeing = 0.0, False      # до какого времени бежим назад от врага
        self.turns = []            # (время, градусы): что уже повёрнуто, но ещё не видно на экране. None: только что

        if initial_fix:
            if lost:
                self.end_view, self.left = initial_fix, END_TURN
            else:
                self.heading -= initial_fix.error
                self.arrival = initial_fix

    def _join(self, node):
        # Нижняя граница поиска кнопок меняется при привязке, но сама по себе
        # ничего не говорит об успехе. При возвращении старые кнопки доступны.
        self.tap_from = node
        h = self.history
        h.skipped.update(i for i in range(node) if h.needs_input(i) and i not in h.pending)

    def _press(self, i, now):
        self.fallback = None
        h = self.history
        if self.success and h.tries.get(i, 0) >= TRIES:
            return self._fail(i)
        h.pending.add(i)
        h.skipped.discard(i)
        h.held.discard(i)
        self.tap_from = min(self.tap_from, i)       # прервут повтор: вернёмся к этой же кнопке
        self.key_node, self.key = i, self.route.nodes[i].tap
        self.key_until = now + self.press.get(self.key, 0.1)
        if self.success:
            self.check = i, self.key_until + CONFIRM
            if self.asked != i:                  # при повторе не сбрасываем: ответ на прошлое нажатие бывает поздним
                self.asked, self.shown = i, self.success(self.gray)
                self.stale = bool(self.shown)
        return Command(frozenset({self.key}))

    def _fail(self, i):
        self.failure = f"нажатие в узле {i} не сработало"
        return Command()

    def _listen(self, gray):
        """Ищем ответ игры с первого нажатия, даже если снова держим клавишу, подходим к кнопке или убегаем."""
        i, seen, before = self.asked, self.success(gray), self.shown
        self.shown = seen
        if not (seen == 1 and before != 1 or seen == 2 and not self.stale):      # надпись от прошлого дела не считается
            return
        h = self.history
        h.pending.discard(i)
        h.skipped.discard(i)
        h.confirmed.add(i)
        if self.key_node == i:
            h.tries[i] = h.tries.get(i, 0) + 1
            self.key_node, self.key_until = None, 0.0
        self.check, self.asked, self.reach_node, self.tap_from = None, None, -1, i + 1

    def _watch(self, now):
        i, until = self.check
        if now > until:
            self.check, self.reach_node = None, -1      # подойдём и нажмём снова
            if self.history.tries.get(i, 0) >= TRIES and not self.fleeing:     # от врага сначала убежим
                self._fail(i)

    def _finish_hold(self, now):
        if self.key_node is not None and now >= self.key_until:
            i, self.key_node = self.key_node, None
            if self.success:                     # решит ответ игры, а не то, что клавишу додержали
                self.history.tries[i] = self.history.tries.get(i, 0) + 1
                return
            self.history.pending.discard(i)
            self.history.held.add(i)
            self.tap_from = i + 1

    def step(self, gray, now, delay=0.12) -> Command:
        command = self._step(gray, now, delay)
        if self.smooth and not command.smooth:
            self.turn_velocity = 0.0
        return command

    @property
    def smooth_path(self):
        return self.smooth and not self.smooth_suspended and not (self.recovery or self.relock)

    def reconcile_turn(self, command, segments, ok):
        """Replace an optimistically planned turn with successful actual input."""
        sent = sum(turn for _, turn in segments)
        self.heading += sent - command.turn
        if self.turns and self.turns[-1] == (None, command.turn):
            self.turns.pop()
            self.turns.extend(segments)
        self.turn_velocity = sent / self.turn_dt if command.smooth and ok and self.turn_dt > 0 else 0.0

    def _target_heading(self, index):
        nodes = self.route.nodes
        first = nodes[index]
        if not self.smooth_path:
            target = nodes[min(len(nodes) - 1, index + LOOKAHEAD)]
            return first.heading if abs(target.heading - first.heading) > SHARP else target.heading
        headings = [first.heading]
        if not first.tap and not first.after:
            for node in nodes[index + 1:index + LOOKAHEAD + 1]:
                if (node.tap or node.after
                        or abs(node.heading - headings[-1]) > SHARP
                        or abs(node.heading - first.heading) > SHARP):
                    break
                headings.append(node.heading)
        return sum(headings) / len(headings)

    def _may_walk(self, error, index):
        """Плавный поворот дольше резкого: его конец проходим на ходу. Перед нажатием и ожиданием ждём, как раньше."""
        near = self.route.nodes[index:index + LOOKAHEAD + 1]
        return abs(error) < (SMOOTH_WALK if self.smooth_path and not any(n.tap or n.after for n in near) else SHARP)

    def _can_advance_stationary(self, node):
        nodes = self.route.nodes
        if self.smooth_path and nodes[node + 1].after:
            return False
        return self._may_walk(nodes[node + 1].heading - self.heading, node)

    def _smooth_turn(self, error, dt):
        if dt <= 0 or error == 0:
            self.turn_velocity = 0.0
            return 0.0
        increment = TURN_ACCEL * dt
        # Reserve braking distance for the next tick as well as this one.
        speed = min(TURN_SPEED, max(increment,
                    math.sqrt(increment ** 2 + 2 * TURN_ACCEL * abs(error)) - increment))
        want = math.copysign(speed, error)
        velocity = max(self.turn_velocity - increment, min(self.turn_velocity + increment, want))
        # A suddenly changed target or an interrupt takes priority over ramping.
        # Never turn past the target, or continue in the wrong direction.
        turn = math.copysign(min(abs(error), abs(velocity * dt)), error) if velocity * error > 0 else 0.0
        self.turn_velocity = turn / dt
        return turn

    def _step(self, gray, now, delay=0.12) -> Command:
        self.taught_wait = False
        self.gray = gray
        nodes, dt = self.route.nodes, 0.0 if self.at is None else min(now - self.at, 0.3)
        # Команда прошлого такта ушла в его конце, а такт в темноте длится до 0,4 с: на этом кадре её ещё не видно.
        self.turns = [((now if delay else self.at) if t is None else t, turn) for t, turn in self.turns]
        self.at = now
        if self.relock and now - self.relock.at > RECOVERY_RELOCK + SEARCH_AFTER:
            self.relock = None
        # A strong pair allows ordinary movement, including shelter selection.
        # Keep the backup only while a retry can still use the original budget.
        if self.fallback and (now >= self.fallback.recovery.deadline
                              or now - self.fallback.at > RECOVERY_RELOCK + 4 * SEARCH_AFTER):
            self.fallback = None
        self.began = now if self.began is None else self.began
        self.black_at = min(self.black_at, now)
        self.dim = float(np.median(gray)) < DARK
        self.seen_at = now if self.seen_at is None else self.seen_at
        self.best_at = min(self.best_at, now)
        if self.asked is not None:
            self._listen(gray)
        if now < self.key_until:
            return Command(frozenset({self.key}))
        self._finish_hold(now)
        if self.check:
            self._watch(now)
        if self.failure:
            return Command()
        if self.check and not self.fleeing:      # стоим у кнопки, пока игра не ответит
            self.seen_at = self.best_at = now
            return Command()
        if self.search:
            return self._search(gray, now, dt)
        if self.fleeing:
            return self._flee(now, dt)
        if now < self.over_until:
            self.seen_at = self.best_at = now
            return Command(frozenset({"s"}))
        if now < self.dodge_until:
            self.seen_at = now
            return Command(frozenset({self.dodge, "shift"}))
        tap = self.next_tap()
        command = self._aim(gray, now, dt, tap)
        if command:
            return command
        self.fix = fix = self.route.locate(gray, self.place, min(BEHIND, int(self.place) - self.floor), min(AHEAD, tap - int(self.place)))
        if self.fallback and fix and now - self.fallback.at >= RECOVERY_RELOCK:
            self.fallback = None
        if self.relock:
            if fix:
                self.relock.seen = now
                if now - self.relock.at >= RECOVERY_RELOCK:
                    self.relock = None
            else:
                # A fresh recovery fix that immediately vanishes is suspect.
                # Do not advance, press a button, or finish from dead reckoning
                # while deciding whether to return to the original corridor.
                if (self.relock.recovery.span is not None and self.blind_tap is not None
                        and self.place <= self.blind_tap + TAP_NEAR
                        and self.route.matcher.prompted(gray, nodes[self.blind_tap].image)):
                    retry, self.blind_tap = self.blind_tap, None
                    return self._press(retry, now)
                if now - self.relock.seen >= SEARCH_AFTER or now >= self.relock.recovery.deadline:
                    self._resume_recovery(now)
                return Command()
        if self.route.now[1] is not None:
            self.black_at = now
        elif now - self.black_at < BLACK_WAIT:           # экран чёрный: стоим, пока что-то не станет видно
            self.seen_at = self.best_at = now
            return Command()
        self.turns = [t for t in self.turns if now - t[0] <= delay]
        drift = self.route.drift(fix.node) if fix and "w" in nodes[fix.node].hold else None
        before, self.raw = self.raw, None if drift is None else drift - fix.error      # поворот камеры не снос
        self.drift = self.raw if None not in (before, self.raw) and before * self.raw > 0 else None      # один замер бывает ложным
        if fix:
            self.arrival = fix
            self.seen_at, self.known = now, fix.node
            pending = sum(d for _, d in self.turns)
            self.heading += 0.7 * (nodes[fix.node].heading - fix.error + pending - self.heading) if abs(
                nodes[fix.node].heading - fix.error + pending - self.heading) < 60 else 0
            ahead = 1 if fix.scale > 1.08 else 0
            node = fix.node
            while node + 1 < len(nodes) and not nodes[node].hold and not nodes[node].tap and self._can_advance_stationary(node):
                node += 1            # здесь только поворачивались, и поворот уже сделан: пора идти, а не стоять
            step = node + ahead - self.place
            if self.place > self.best + 0.5:
                self.best, self.best_at = self.place, now
            if step > 0 or now - self.best_at < STALL:       # в тёмных местах соседние кадры одинаковы: не стоять вечно
                self.place += 0.5 * step
            turn = self._passed(fix)
            if turn:
                self.over_node, self.place = turn, float(turn)
                self.over_until = now + min(1.5, 1.6 * STEP * self.excess / CLOSER)     # назад идём медленнее, чем бежали
                return Command(frozenset({"s"}))
        index = int(min(self.place, len(nodes) - 1))
        if now - self.began < max((n.after for n in nodes[self.start:index + 1]), default=0.0):     # узел с ожиданием могли и перескочить
            self.taught_wait = True
            self.seen_at = self.best_at = now
            self.past = []
            return Command()
        if self.blind_tap is not None:           # нажали вслепую: увидим подсказку, нажмём ещё раз
            node = nodes[self.blind_tap]
            if self.place > self.blind_tap + TAP_NEAR:
                self.blind_tap = None
            elif self.route.matcher.prompted(gray, node.image):
                retry, self.blind_tap = self.blind_tap, None
                command = self._press(retry, now)
                self.seen_at = self.best_at = self.key_until
                return command
        if tap < len(nodes) and self.place >= tap - TAP_NEAR and self.route.matcher.prompts(nodes[tap].image):
            command = self._reach(gray, now, dt, tap)
            if command:
                return command
        if self._stuck(now):
            return Command(frozenset({self.dodge, "shift"}))
        error = self._target_heading(index) - self.heading
        aligned = self._may_walk(error, index)
        short = self._short(fix, now)
        if short:
            error = nodes[fix.node].heading - self.heading
            aligned = abs(error) < SHARP
            self.place = min(self.place, float(fix.node))
        elif self.fallback and not fix and self.place >= len(nodes) - END_NODES:
            if now - self.seen_at <= SEARCH_AFTER * (4 if self._blind(index) else 1):
                return Command()
        elif aligned and not self._waits_for_dark(gray, now):
            self.place += dt / STEP
        self.place = min(max(self.place, self.floor), tap, len(nodes) - 1.0)
        for i in range(max(self.floor, int(self.place) - 6) + 1, int(self.place) + 1):              # крутой поворот сделан: назад за него не откатываем
            there = fix and fix.node == i - 1 and fix.scale >= 0.98       # дошли до последнего узла перед поворотом: теперь только поворачивать
            if abs(nodes[i].heading - nodes[i - 1].heading) > SHARP and (there or abs(nodes[i].heading - self.heading) < SHARP):
                self.floor = i
        index = int(self.place)
        if tap <= index:
            return self._press(tap, now)
        blind = self._blind(index)       # в темноте узнавать нечего: идём по памяти
        if now - self.seen_at > SEARCH_AFTER * (4 if blind else 1):
            if self.fallback:
                self.relock, self.fallback = self.fallback, None
                self._resume_recovery(now)
                return Command()
            self.search, self.back = 1, now + BACK_OFF
            self.look_at = self.back + SEARCH_WAIT
            return Command()
        self.done = self.place >= len(nodes) - 1.5 and abs(error) < 3
        if self.done:
            return Command()
        limit = TURN_SPEED * dt
        self.turn_dt = dt
        turn = (self._smooth_turn(error, dt) if self.smooth_path else
                max(-limit, min(limit, error * (1 if abs(error) > 20 else min(1, GAIN * dt)))))
        self.heading += turn
        self.turns.append((None, turn))
        go = index
        while go + 1 < len(nodes) and not nodes[go].hold and not nodes[go].tap and self._can_advance_stationary(go):
            go += 1              # поворот на месте уже сделан: не стоять, а идти, как дальше по показу
        hold = nodes[go].hold if aligned and index < len(nodes) - 1 else frozenset()
        if short and aligned:
            hold = frozenset({"w", "shift"})
        if "w" in hold and self.drift is not None and SIDE_FROM < abs(self.drift) < SIDE_TO:
            hold |= {"d" if self.drift > 0 else "a"}
        if "w" not in hold:
            self.past = []
        return Command(hold, None, turn, smooth=self.smooth_path)

    def flee(self, now, angle=0.0):
        """Прерываем поиск и нажатие. Первые шаги делаем от врага, видимого сейчас."""
        if now < self.flee_until:
            return False
        self.turn_velocity = 0.0
        self._end_candidate("interrupted")
        self.ordinary = None
        tentative = self.relock is not None
        # A motion backup widens the recovery corridor without invalidating the heading.
        backup, self.fallback = self.relock or self.fallback, None
        previous = self.recovery or (backup.recovery if backup else None)
        self.recovery, self.relock = Recovery(self.place, previous), None
        self.end_view = None
        self._finish_hold(now)
        if self.key_node is not None:
            self.blind_tap = None
        self.reach_node = -1        # вернёмся к кнопке: подсказку ждём заново
        self.key_until, self.key, self.key_node = 0.0, None, None
        lost = self.fleeing and self.off_route       # с прошлого побега место ещё не узнали
        self.off_route = tentative or lost or bool(self.search) or self.place <= self.start
        self.blind_until = 0.0
        self.search, self.left, self.back = 0, 0.0, 0.0
        self.turns.clear()
        # Во время поиска курс маршрута ненадёжен. Разворот отсчитываем от камеры.
        self.escape_heading = self.heading + (180 if angle < 0 else -180)
        self.escape_side = "d" if angle < 0 else "a" if angle > 0 else None
        self.turning_away = True
        self.flee_until, self.fleeing = now + FLEE, True
        self.dodge_until = self.over_until = 0.0
        return True

    def listen(self, gray):
        """The game may answer a route button while we are already hiding."""
        if self.asked is not None:
            self._listen(gray)

    def suspend_for_hide(self):
        """Keep pending actions and the awaited answer, but discard partially executed input."""
        self.turn_velocity = 0.0
        self.key_until, self.key, self.key_node = 0., None, None
        self.check, self.blind_tap = None, None
        self.reach_node = -1
        self.turns.clear()
        self._end_candidate("interrupted")
        self.ordinary = self.end_view = None
        if self.recovery:
            self.recovery.previous = self.recovery.features = None

    def recover_after_hide(self, now):
        """A shelter changes the view; re-localize over GP-18's escape corridor."""
        self._end_candidate("interrupted")
        self.relock, self.fallback = self.relock or self.fallback, None
        previous = self.recovery or (self.relock.recovery if self.relock else None)
        self.recovery, self.relock = Recovery(self.place, previous), None
        self.recovery.deadline = now + RECOVERY_LIMIT
        self.fleeing, self.flee_until = False, 0.
        self.search, self.look_at, self.back, self.left = 1, now, 0., 0.
        self.off_route = True
        self.seen_at = self.best_at = now

    def resume_failed_hide(self, now):
        """One bounded shelter attempt per recovery episode; resume the escape."""
        if self.fleeing:
            self.flee_until = now + FLEE
        elif self.recovery:
            self.recover_after_hide(now)
        else:
            self.look_at = self.seen_at = self.best_at = now

    def _flee(self, now, dt):
        nodes, run = self.route.nodes, now < self.flee_until
        self.seen_at = self.best_at = now
        if now >= self.flee_until + CALM:           # тихо: узнаём, где мы, и идём дальше
            self.recovery.deadline = self.flee_until + CALM + RECOVERY_LIMIT
            self.recovery.low = min(self.recovery.low, self.place)
            self.recovery.high = max(self.recovery.high, self.place)
            self.fleeing, self.search, self.look_at, self.back = False, 1, now, 0.0
            return Command()
        if run and self.turning_away:
            delta = self.escape_heading - self.heading
            if abs(delta) >= 40:
                limit = TURN_SPEED * dt
                turn = max(-limit, min(limit, delta))
                self.heading += turn
                # Сначала пятимся, на четверти оборота уходим боком.
                hold = {"s"} if abs(delta) > 120 else set()
                if self.escape_side or not hold:
                    hold.add(self.escape_side or ("d" if delta > 0 else "a"))
                return Command(frozenset(hold), None, turn)
            self.turning_away = False
            self.blind_until = now + BLIND_RUN
        if self.off_route:
            # Не идём по устаревшему курсу и не меняем оценку места без привязки.
            target = self.escape_heading + (0 if run else 180)
            error = (target - self.heading + 180) % 360 - 180
            limit = TURN_SPEED * dt
            turn = max(-limit, min(limit, error))
            self.heading += turn
            return Command(frozenset({"w", "shift"}) if run and now < self.blind_until else frozenset(), None, turn)
        index = int(self.place)
        while run and index > self.start and "w" not in nodes[index].hold:
            index -= 1
        error = (nodes[index].heading + (180 if run else 0) - self.heading + 180) % 360 - 180
        limit = TURN_SPEED * dt
        turn = max(-limit, min(limit, error))
        self.heading += turn
        go = run and abs(error) < 40 and self.place > self.start
        if go:
            distance, side = self.recovery.retreat(self.gray, now, dt, abs(turn) > 1)
            if side:
                return Command(frozenset({side, "shift"}))
            if distance:
                origin = self.place if index == int(self.place) else float(index)
                self.place = max(float(self.start), origin - distance)
                self.recovery.low = min(self.recovery.low, self.place)
        else:
            self.recovery.previous = None
        return Command(frozenset({"w", "shift"}) if go else frozenset(), None, turn)

    def pause_walk(self, now):
        """Боковой шаг не превращается в пройденные узлы или застревание."""
        self.turn_velocity = 0.0
        if self.at is not None and self.reach_node >= 0:
            self.reach_at += now - self.at
            self.reach_seen += now - self.at
        self.at = self.seen_at = self.best_at = now
        self.past = []

    def _passed(self, fix):
        """Проскочили место крутого поворота: вид крупнее показанного. Узел поворота, до которого надо отойти, или None."""
        nodes = self.route.nodes
        turn = next((i for i in (fix.node + 1, fix.node + 2) if i < len(nodes) and abs(nodes[i].heading - nodes[i - 1].heading) > 2 * SHARP), None)
        if not turn or turn == self.over_node or "w" not in nodes[turn - 1].hold or nodes[turn].dark:
            return None
        self.excess = float(np.log(fix.scale)) - CLOSER * (turn - 1 - fix.node)
        return turn if self.excess > OVER else None

    def _short(self, fix, now):
        """Узел узнан, но издалека: сначала дойти до него, потом поворачивать дальше."""
        nodes = self.route.nodes
        turn = fix and any(abs(b.heading - a.heading) > SHARP for a, b in zip(nodes[fix.node:fix.node + 3], nodes[fix.node + 1:fix.node + 3]))
        if not turn or fix.scale >= SHORT or not any("w" in n.hold for n in nodes[max(0, fix.node - 2):fix.node + 1]):
            return False
        if self.short_node < fix.node - 3 or self.short_node > fix.node + 3:
            self.short_node, self.short_at = fix.node, now
            self.short_for = min(SHORT_WAIT, 1.2 * STEP * float(np.log(1 / fix.scale)) / CLOSER)     # столько до него идти, не дольше: пробежим мимо
        return now - self.short_at < self.short_for

    def next_tap(self):
        """Ближайший узел с несделанным нажатием: дальше него место не продвигаем."""
        h = self.history
        return next((i for i in range(self.tap_from, len(self.route.nodes)) if h.needs_input(i)), len(self.route.nodes))

    def _reach(self, gray, now, dt, tap):
        """Подбираемся к кнопке, пока не появится подсказка. None: ещё идём обычным путём."""
        node = self.route.nodes[tap]
        seen = self.route.matcher.prompted(gray, node.image)
        if self.place < tap - 1 and (not seen or abs(node.heading - self.heading) > TAP_TURN):
            return None
        if self.reach_node != tap:
            self.reach_at = self.reach_seen = now
        self.reach_node = tap
        if seen or now - self.reach_at > TAP_WAIT:
            self.blind_tap = None if seen or self.success else tap     # с ответом игры повтор решит _watch
            self.place = float(tap)
            command = self._press(tap, now)
            self.seen_at = self.best_at = self.key_until
            return command
        self.seen_at = self.best_at = now
        found = self.route.matcher.compare(self.route.now, node.features)
        found = found if found and found[0] >= ENOUGH else None
        self.reach_seen = now if found else self.reach_seen
        away = now - self.reach_seen
        look = LOOK[int((away - 2 * REACH_BACK) / LOOK_STEP) % len(LOOK)] if away > 2 * REACH_BACK else 0     # отошли, а кнопки нет: осмотреться
        error = found[1] - sum(d for _, d in self.turns) if found else node.heading + look - self.heading
        limit = TURN_SPEED * dt
        turn = max(-limit, min(limit, error * min(1, GAIN * dt)))
        self.heading += turn
        self.turns.append((None, turn))
        if away > REACH_BACK and not look:       # перед глазами пустая стена: отойти, пока кнопка не покажется
            return Command(frozenset({"s"}), None, turn)
        near = found[2] if found else 0.9
        step = "w" if near < 0.98 else "s" if near > 1.08 else ""
        go = step and abs(error) < SHARP and (near < 0.8 or (now - self.reach_at) % 0.45 < 0.15)     # вблизи шажками
        return Command(frozenset(step if go else ""), None, turn)

    def _aim(self, gray, now, dt, tap):
        """Нажали, а игра молчит: подсказка видна и сбоку от кнопки. Повернуться к самой кнопке, если надо, осмотревшись по кругу.
        None: повёрнуты, не нашли или искать не нужно."""
        if self.asked != tap or not self.history.tries.get(tap) or self.aimed == tap or self.place < tap - 1:
            self.aim = None
            return None
        node = self.route.nodes[tap]
        if self.aim is None:
            self.aim = [0, 0.0, now, False]      # взглядов, осталось повернуть, когда смотреть, кнопка найдена
        looks, left, at, found = self.aim
        self.seen_at = self.best_at = now
        self.past = []
        if left:
            limit = TURN_SPEED * dt
            turn = max(-limit, min(limit, left))
            self.heading += turn
            self.aim[1:3] = left - turn, now + SEARCH_WAIT
            return Command(turn=turn)
        if now < at:
            return Command()
        if found:
            self.aim, self.aimed = None, tap
            return None
        fix = self.route.locate(gray, tap, AIM_NODES, 0)
        if fix:
            self.heading = self.route.nodes[fix.node].heading - fix.error      # своё направление могли считать неверно
            left = node.heading - self.heading
            if not looks and abs(left) < SHARP:  # и так смотрим на неё
                self.aim, self.aimed = None, tap
                return None
            self.aim[1], self.aim[3] = left, True
        elif looks < 360 // AIM_STEP:
            self.aim[:2] = looks + 1, float(AIM_STEP)
        else:                                    # полный круг: смотрим туда же, откуда начали
            self.heading -= 360
            self.aim, self.aimed = None, tap
            return None
        return Command()

    def _stuck(self, now):
        """Держим «вперёд» уже STILL секунд, а картинка та же: упёрлись. Поворот камеры не в счёт."""
        if self.place > self.dodge_place + 6:
            if self.dodges:
                self.route.learn(self.dodge_place, self.dodge)
            self.dodges = 0
        self.past = [x for x in self.past if now - x[0] <= STILL + 0.4] + [(now, self.route.now)]
        old = self.past[0]
        if now - old[0] < STILL or self.dodges >= len(DODGE):
            return False
        pairs = self.route.matcher.pairs(self.route.now, old[1], 12)
        if not pairs:
            return False
        if parallax(*pairs, self.route.matcher.focal) > MOTIONLESS:
            return False
        if self.fix is None:                 # эти узлы насчитали, стоя на месте
            self.place = max(float(self.floor), self.place - (now - old[0]) / STEP)
        side, seconds = DODGE[self.dodges]
        if not self.dodges:
            known = self.route.known_dodge(self.place)      # как обошли в прошлый раз, иначе куда ведёт путь, иначе влево
            self.dodge_side = known or (1 if self.drift and 8 < self.drift < SIDE_TO else -1)
        self.dodge, self.dodges = "d" if side * self.dodge_side > 0 else "a", self.dodges + 1
        self.dodge_place, self.past, self.dodge_until = self.place, [], now + seconds
        self.best_at = self.dodge_until
        return True

    def _blocked(self, node, now):
        """Второй раз очнулись позади того же места: прямо не пройти. Обходим сбоку, а если сторона уже известна, сразу."""
        same = self.slip_node is not None and abs(node - self.slip_node) <= 2 * DODGE_NEAR
        self.slips, self.slip_node = self.slips + 1 if same else 1, node
        known = self.route.known_dodge(node)
        turn = self.slips - (1 if known else 2)
        if turn < 0:
            return
        side, seconds = AROUND[turn % len(AROUND)]
        self.dodge = "d" if side * (known or -1) > 0 else "a"
        self.dodge_until = self.best_at = now + seconds
        self.past = []

    def _blind(self, i):
        return self.dim or self.route.nodes[i].dark or self.route.nodes[max(0, i - 5)].dark

    def _waits_for_dark(self, gray, now):
        nodes, i = self.route.nodes, int(self.place)
        if i == 0 or not nodes[i].dark or nodes[i - 1].dark or np.median(gray) < LIT:
            return False
        if self.dark_node != i:
            self.dark_node, self.dark_at = i, now
        return now - self.dark_at < DARK_WAIT

    def _candidate_event(self, candidate, result, **extra):
        self.recovery_events.append(dict(node=candidate.fix.node, points=candidate.fix.points,
                                         result=result, **extra))

    def _end_candidate(self, result, **extra):
        context = self.recovery or self.ordinary
        if context and context.candidate:
            candidate = context.candidate
            self._candidate_event(candidate, result, **extra)
            context.candidate = None
            return candidate

    def _resume_recovery(self, now):
        previous, self.relock = self.relock, None
        recovery = previous.recovery
        # Avoid endlessly re-accepting the same bad fix from the same view.
        for observation in previous.accepted:
            recovery.reject(observation)
        if recovery.span is None:
            self.recovery = recovery
        else:
            self.ordinary, self.span = recovery, recovery.span
        recovery.features = recovery.best = recovery.candidate = None
        recovery.move_until = None
        self._candidate_event(previous.accepted[-1], "resumed")
        self.place = min(previous.place, min(self.history.pending, default=len(self.route.nodes)))
        self.tap_from = min(previous.tap_from, min(self.history.pending, default=len(self.route.nodes)))
        self.heading += previous.heading_offset
        self.search, self.left, self.back, self.look_at = previous.search + 1, 0., 0., now
        self.fix, self.floor, self.turns, self.past, self.raw, self.drift = None, 0, [], [], None, None
        self.dodge_until = self.over_until = 0.
        self.short_node, self.reach_node = -9, -1
        self.off_route = True
        self.seen_at = self.best_at = now
        if now >= recovery.deadline or self.search > SEARCH_TURNS:
            self._give_up(now)

    def _give_up(self, now):
        """С этого места дорогу не узнать. Идём туда, где вид открытее, и ищем оттуда шире."""
        old = self.recovery or self.ordinary
        if self.known > self.wander_from:       # с прошлого раза прошли дальше: это другая потеря
            self.wanders, self.wander_from, self.wander_way = 0, self.known, None
        if self.wanders >= WANDERS or not old.views:
            self.lost = True
            return
        self.wanders += 1
        back = None if self.wander_way is None else self.wander_way + 180
        way = max(old.views, key=lambda v: v[0] * (0.5 if back is not None and abs(wrap_angle(v[1] - back)) < 60 else 1))[1]
        self.recovery, self.ordinary = Recovery(self.place, old if self.recovery else None), None
        # Старт без известного места ищет по всему маршруту, так и продолжаем.
        self.recovery.low = 0 if self.span > SEARCH_SPAN else max(0, self.recovery.low - WANDER_WIDER)
        self.recovery.high = len(self.route.nodes) if self.span > SEARCH_SPAN else self.recovery.high + WANDER_WIDER
        self.recovery.deadline = now + RECOVERY_LIMIT
        self.recovery.wide, self.recovery.wander_until = True, 0.
        self.wander_way = way
        self.wander_events.append(dict(number=self.wanders, place=round(self.place, 1), heading=round(way)))
        self.left, self.back, self.end_view = wrap_angle(way - self.heading), 0., None
        self.search = 1 + 360 // SEARCH_STEP        # на новом месте хватит одного круга

    def _search(self, gray, now, dt) -> Command:
        ordinary = self.recovery is None
        if ordinary and self.ordinary is None:
            self.ordinary = Recovery(self.place)
            self.ordinary.span = self.span
            self.ordinary.deadline = now + SEARCH_LIMIT
        recovery = self.recovery or self.ordinary
        if self.lost or now >= recovery.deadline:
            self._end_candidate("timeout")
            self._give_up(now)
            return Command()
        if now < self.back:
            return Command(frozenset({"s"}))
        if self.left:
            limit = TURN_SPEED * dt
            turn = max(-limit, min(limit, self.left))
            self.left -= turn
            self.heading += turn
            self.look_at = now + SEARCH_WAIT
            return Command(turn=turn)
        if recovery.wander_until is not None:
            if not recovery.wander_until:
                recovery.wander_until = now + WANDER_RUN
            if now < recovery.wander_until:
                _, side = recovery.retreat(gray, now, dt, False)    # упёрлись: обходим боком
                return Command(frozenset({side or "w"}))
            recovery.wander_until = recovery.previous = None
            self.look_at = now + SEARCH_WAIT
            return Command()
        if now < self.look_at:
            return Command()
        if recovery.move_until is not None:
            if not recovery.move_until:
                recovery.move_until = now + BACK_OFF
            if now < recovery.move_until:
                keys = {"w"} if recovery.view_score >= 5 else {"s", "a"}
                return Command(frozenset(keys))
            recovery.move_until = None
            self.look_at = now + SEARCH_WAIT
            return Command()
        if ordinary:
            recovery.observe_view(gray, self.heading)
            span = self.span * (3 if self.search > 1 + 360 // SEARCH_STEP else 1)
            stop = self.next_tap() if self.span <= SEARCH_SPAN else len(self.route.nodes)
            # При старте в середине могут остаться нерешённые кнопки позади.
            stop = min(stop, min((i for i in self.history.pending if i >= self.place), default=stop))
            # Место могли насчитать вслепую, стоя у косяка: назад смотрим от последнего узнанного узла.
            blind = min(RECOVERY_MARGIN, max(0, int(self.place) - self.known))
            fix = self.route.locate(gray, self.place, span + blind, min(span, stop - int(self.place)))
            if fix and (fix.node > stop or fix.node in recovery.excluded):
                fix = None
        else:
            stop = min(self.next_tap(), min(self.history.pending, default=len(self.route.nodes)))
            complete, fix = recovery.scan(self.route, gray, stop, self.heading)
            self.fix = None
            if not complete:
                return Command()
            # A late interaction answer can change the pending boundary during
            # batched scanning. Never accept a fix beyond the current barrier.
            if fix and fix.node > stop:
                fix = None
        first, self.end_view = self.end_view, None
        near_end = fix and fix.node >= len(self.route.nodes) - END_NODES
        accepted = ()
        if first:
            if not near_end or abs(fix.node - first.node) > 1 or abs(first.error - fix.error - END_TURN) > 4:
                fix = None
        elif near_end and not recovery.candidate:
            self.end_view, self.left = fix, END_TURN
            self.fix = None
            return Command()
        else:
            candidate = recovery.candidate
            if candidate:
                other = recovery.observation(fix) if fix else None
                reason = candidate.rejection(other, self.route.nodes)
                if reason is None:
                    self._end_candidate("confirmed", confirmed_node=fix.node, confirmed_points=fix.points)
                    accepted = candidate, other
                else:
                    self._end_candidate("rejected", reason=reason, observed_node=fix.node if fix else None,
                                        observed_points=fix.points if fix else None)
                    recovery.reject(candidate)
                    fix = None
            elif fix:
                other = recovery.observation(fix)
                if fix.points < RECOVERY_STRONG:
                    self.fix = None
                    recovery.candidate = other
                    self._candidate_event(other, "proposed")
                    # Второй взгляд в сторону показанного вида: от него узнанное уходит за край кадра.
                    self.left = -PROBE_TURN if fix.error < 0 else PROBE_TURN
                    return Command()
                accepted = (other,)
        self.fix = fix
        if fix:
            self.arrival = fix
            slipped = ordinary and SLIP[0] <= self.place - fix.node <= SLIP[1]
            heading = self.route.nodes[fix.node].heading - fix.error
            if ordinary:
                self.search_events.append(dict(node=fix.node, points=fix.points, scale=float(fix.scale),
                                               previous_place=self.place))
                self.ordinary = None
            # Сильному узнаванию при обычном поиске верим и без него: дальше бывает участок,
            # где узнавать нечего, и стоять там хуже, чем идти по памяти.
            if ordinary and fix.points >= RECOVERY_STRONG:
                if accepted and len(accepted) == 2 and self.search < SEARCH_TURNS:
                    self.fallback = RecoveryReturn(recovery, now, now, self.place, self.tap_from, self.search,
                                                   self.heading - heading, accepted)
            elif accepted:
                self.relock = RecoveryReturn(recovery, now, now, self.place, self.tap_from, self.search,
                                             self.heading - heading, accepted)
            self.place, self.heading, self.known = float(fix.node), heading, fix.node
            self.floor = 0
            self.search, self.seen_at, self.turns, self.span = 0, now, [], SEARCH_SPAN
            if not ordinary:
                self.recovery = None
                self.past, self.raw, self.drift = [], None, None
            self._join(fix.node)
            self.best, self.best_at = self.place, now
            if slipped:
                self._blocked(fix.node, now)
            return Command()
        self.search += 1
        if self.search > SEARCH_TURNS:
            self._give_up(now)
            return Command()
        self.left = float(SEARCH_STEP)
        if self.search == 1 + 360 // SEARCH_STEP:
            if not ordinary or recovery.view_score >= 5:
                self.left = (recovery.direction - self.heading + 180) % 360 - 180
                recovery.move_until = 0.
            else:
                self.back = now + BACK_OFF
        return Command()
