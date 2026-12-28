"""Быстрая локальная проверка кадра (OpenCV, без сети). Пороги подобраны на 3516 кадрах записей."""
import cv2
import numpy as np

from .state import Reflex

SIZE = (1152, 720)               # к этому размеру приводится любой кадр
PROMPT_SCORE = 0.7               # на записях: с подсказкой от 0.93, без неё до 0.46
DONE_SCORE = 0.65      # надпись об успехе: на записях от 0.75, без неё до 0.58
STILL = 0.14                     # разница кадров 64x40 без учёта яркости. Вживую: у стены до 0.09, на ходу от 0.23
STILL_GAP = 0.3                  # с: между сравниваемыми кадрами
STUCK_AFTER = 1.2                # с: идём вперёд, а картинка стоит


def watch_open(image, menu_bar):
    """The specific Fazwatch band, not generic absence of gameplay."""
    if menu_bar is None:
        return False
    if (image.shape[1], image.shape[0]) != SIZE:
        image = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
    bar = image[4:14, 200:900].reshape(-1, 3).mean(0)
    return bool((np.abs(bar - menu_bar) < 8).all())


def playing(image, menu_bar=None) -> bool:
    """False для камер и карты, помех, чёрного экрана и советов. Меню паузы так не распознаётся."""
    small = cv2.resize(image, (144, 90), interpolation=cv2.INTER_AREA).astype(np.int16)
    gray, saturation = small.mean(2), (small.max(2) - small.min(2)).mean()
    lit = (gray > 25).mean()
    if lit < 0.035 or (saturation < 1 and lit < 0.1):
        return False
    if saturation < 6 and gray.mean() > 90:
        return False
    if menu_bar is None:
        return True
    bar = image[4:14, 200:900].reshape(-1, 3).mean(0)
    return not (np.abs(bar - menu_bar) < 8).all()


class ReflexObserver:
    def __init__(self, profile):
        self.menu_bar, self.area, self.template = profile.menu_bar, profile.hide_area, self._load(profile.hide_template)
        self.use_area, self.use_template, self.use_since = profile.use_area, self._load(profile.use_template), None
        self.exit_area, self.exit_template = profile.exit_area, self._load(profile.exit_template)
        self.pause_area, self.pause_template = profile.pause_area, self._load(profile.pause_template)
        self.over_area, self.over_template = profile.over_area, self._load(profile.over_template)
        self.done_areas, self.done_template = (profile.done_area, profile.done_corner), self._load(profile.done_template)
        self.anchor = None        # (время, маленький кадр)
        self.still_since = None
        self.stuck_since = None

    @staticmethod
    def _load(path):                 # imread не открывает пути с кириллицей
        return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE) if path else None

    def hide_prompt(self, image) -> bool:
        if self.template is None:
            return False
        x0, y0, x1, y1 = self.area
        white = (image[y0:y1, x0:x1].min(2) > 150).astype(np.uint8) * 255
        return bool(cv2.matchTemplate(white, self.template, cv2.TM_CCOEFF_NORMED).max() >= PROMPT_SCORE)

    def route_hide_prompt(self, gray) -> bool:
        """High-confidence candidate on a 576x360 taught grayscale frame.

        The live detector still controls entry. Matching the specific hide
        prompt twice in succession only seeds local route memory.
        """
        if self.template is None or gray.shape != (360, 576):
            return False
        x0, y0, x1, y1 = self.area
        # Preserve half-pixel origin by cropping an enclosing even rectangle.
        crop = gray[y0//2:(y1+1)//2, x0//2:(x1+1)//2]
        up = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        area = up[y0%2:y0%2+y1-y0, x0%2:x0%2+x1-x0]
        white = (area > 150).astype(np.uint8) * 255
        return bool(cv2.matchTemplate(white, self.template, cv2.TM_CCOEFF_NORMED).max() >= .80)

    @staticmethod
    def _found(image, template, area) -> bool:
        if template is None:
            return False
        x0, y0, x1, y1 = area
        gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        return bool(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED).max() >= PROMPT_SCORE)

    def paused(self, image) -> bool:
        return self._found(image, self.pause_template, self.pause_area)

    def over(self, image):
        """Проиграли: на экране надпись о конце игры."""
        return self._found(image, self.over_template, self.over_area)

    def done(self, gray) -> int:
        """Игра ответила на нажатие: 1 надпись в середине, 2 уже в углу, 0 нет. gray: серый кадр 576x360, как у маршрута."""
        for place, area in enumerate(self.done_areas, 1):
            if area:
                x0, y0, x1, y1 = area
                text = cv2.morphologyEx(gray[y0:y1, x0:x1], cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8))
                if cv2.matchTemplate(text, self.done_template, cv2.TM_CCOEFF_NORMED).max() >= DONE_SCORE:
                    return place
        return 0

    def observe(self, image, at: float, walking: bool) -> Reflex:
        """image: BGR без рамки окна. walking: бот сейчас держит «вперёд» и не поворачивает."""
        if (image.shape[1], image.shape[0]) != SIZE:
            image = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
        in_game = playing(image, self.menu_bar) and not self.paused(image)
        self._track(image, at, walking and in_game)
        hide = in_game and self.hide_prompt(image)
        if not in_game or hide or not self._found(image, self.use_template, self.use_area):
            self.use_since = None
        elif self.use_since is None:
            self.use_since = at
        return Reflex(at, in_game, hide, self.use_since, self.stuck_since,
                      in_game and self._found(image, self.exit_template, self.exit_area))

    def _track(self, image, at, walking):
        if not walking:
            self.anchor = self.still_since = None      # stuck_since остаётся: иначе поворот отменил бы сам себя
            return
        small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64, 40)).astype(np.float32)
        small = (small - small.mean()) / (small.std() + 1)      # свет мигает, это не движение
        if self.anchor is None:
            self.anchor = at, small
        elif at - self.anchor[0] >= STILL_GAP:
            if np.abs(small - self.anchor[1]).mean() >= STILL:
                self.still_since = self.stuck_since = None
            elif self.still_since is None:
                self.still_since = self.anchor[0]
            self.anchor = at, small
        if self.still_since is not None and at - self.still_since >= STUCK_AFTER:
            self.stuck_since, self.still_since = at, None   # новое событие, отсчёт заново
