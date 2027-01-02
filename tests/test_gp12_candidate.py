"""GP-12, вариант C: придуманный коридор с известными местом и углом. В игре не проверено."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from bot.gp12_candidate import GAP, SIFT_MOST, Candidate
from bot.route import SIZE, Matcher

FOCAL = SIZE[0] / 2          # 90 градусов
WIDTH, HEIGHT, LONG = 2.0, 1.5, 60.0     # метров: до стены, до пола и потолка, до торца
TEXEL = 40                   # точек текстуры на метр
RAYS = np.stack(np.meshgrid((np.arange(SIZE[0]) - SIZE[0] / 2) / FOCAL, (np.arange(SIZE[1]) - SIZE[1] / 2) / FOCAL), -1)


def texture(rng, height, width, base=70):
    image = np.full((height, width), base, np.uint8)
    for _ in range(height * width // 500):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        w, h = (int(v) for v in rng.integers(4, 30, 2))
        cv2.rectangle(image, (x, y), (x + w, y + h), int(rng.integers(20, 230)), -1)
    return cv2.GaussianBlur(image, (3, 3), 0)


class Corridor:
    def __init__(self, seed, period=None):
        """period: через столько метров стены повторяются (похожие места)."""
        rng = np.random.default_rng(seed)
        length = int((period or LONG) * TEXEL)
        self.sides = [texture(rng, int(2 * h * TEXEL), length) for h in (HEIGHT, HEIGHT, WIDTH, WIDTH)]
        self.end = texture(rng, int(2 * HEIGHT * TEXEL), int(2 * WIDTH * TEXEL))

    def view(self, z, yaw=0.0, x=0.0):
        """Камера на глубине z, повёрнута на yaw градусов вправо, смещена на x вправо."""
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        dx, dz, dy = RAYS[..., 0] * c + s, c - RAYS[..., 0] * s, RAYS[..., 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            far = np.stack([(-WIDTH - x) / dx, (WIDTH - x) / dx, -HEIGHT / dy, HEIGHT / dy, (LONG - z) / dz])
        far[~(far > 1e-6)] = np.inf
        side, t = far.argmin(0), far.min(0)
        px, py, pz = x + t * dx, t * dy, z + t * dz
        out = np.zeros(SIZE[::-1], np.uint8)
        for i in range(5):
            v = (py + HEIGHT if i in (0, 1, 4) else px + WIDTH) * TEXEL
            u = (px + WIDTH if i == 4 else pz) * TEXEL
            image = self.end if i == 4 else self.sides[i]
            got = cv2.remap(image, np.float32(u % image.shape[1]), np.float32(v), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out[side == i] = got[side == i]
        return out


def enemy(gray, box, seed=0):
    """Пёстрый враг поверх кадра: со стенами не движется."""
    x0, y0, x1, y1 = box
    out, skin = gray.copy(), texture(np.random.default_rng(seed), y1 - y0, x1 - x0, 150)
    cx, cy = max(x0, 0), max(y0, 0)
    part = out[cy:y1, cx:x1]
    part[:] = skin[cy - y0:cy - y0 + part.shape[0], cx - x0:cx - x0 + part.shape[1]]
    return out


STEP, SPEED, FRAME = 0.6, 3.0, 0.1      # метров между узлами, м/с, с


def yaw(k):
    return 4 * np.sin(k / 6)


class CandidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world, cls.other = Corridor(11), Corridor(99)
        cls.anchors = [cls.world.view(5 + i * STEP) for i in range(12)]
        cls.frames = [cls.world.view(5 + k * SPEED * FRAME, yaw(k)) for k in range(18)]
        cls.ready = Candidate(cls.anchors)

    def setUp(self):
        with patch.object(Matcher, "features", side_effect=self.ready.features):      # опорные кадры уже разобраны
            self.candidate = Candidate(self.anchors)

    def step(self, k, image=None, boxes=(), span=range(12), at=None):
        return self.candidate.step(self.frames[k] if image is None else image, k * FRAME if at is None else at, boxes, span)

    def right(self, fix, k):
        self.assertIsNotNone(fix, k)
        self.assertLessEqual(abs(fix.node - k * SPEED * FRAME / STEP), 1.01, k)
        self.assertAlmostEqual(fix.error, -yaw(k), delta=2, msg=str(k))

    def test_follows_translation_and_rotation_mostly_without_sift(self):
        how = []
        for k in range(18):
            self.right(self.step(k), k)
            how.append(self.candidate.last)
        self.assertEqual("sift", how[0])
        self.assertGreater(how.count("flow"), 12)

    def test_moving_enemy_does_not_pull_the_heading(self):
        for k in range(14):
            box = (30 + 14 * k, 60, 230 + 14 * k, 340)
            self.right(self.step(k, enemy(self.frames[k], box), [(*box, k * FRAME)]), k)

    def test_only_fresh_boxes_hide_the_picture(self):
        whole = (0, 0, *SIZE)
        for seen, hidden in ((1.0, True), (0.61, True), (0.5, False), (1.1, False)):      # сейчас 1.0
            fix = self.candidate.step(self.frames[0], 1.0, [(*whole, seen)], range(12))
            self.assertEqual(hidden, fix is None, seen)
            self.candidate.clock = None

    def test_dark_cut_and_covered_frames_give_nothing_and_then_recover(self):
        covered = enemy(self.frames[4], (0, 0, *SIZE))
        for bad in (np.zeros(SIZE[::-1], np.uint8), np.full(SIZE[::-1], 90, np.uint8), self.other.view(6.5), covered):
            self.setUp()
            for k in range(3):
                self.right(self.step(k), k)
            for k in range(3, 6):
                self.assertIsNone(self.step(k, bad))
                self.assertIsNone(self.candidate.track)
            self.right(self.step(6), 6)
            self.assertEqual("sift", self.candidate.last)

    def test_unknown_place_is_never_named(self):
        for k in range(12):
            self.assertIsNone(self.step(k, self.other.view(5 + k * SPEED * FRAME, yaw(k))))

    def test_never_leaves_the_span(self):
        for span in ([0, 1], [3], [4, 5], [11]):
            self.setUp()
            for k in range(8):
                self.step(k)
            last = self.candidate.track.found.fix.node
            fix = self.step(8, span=span)
            self.assertTrue(fix is None or fix.node in span, span)
            if last not in span:                 # прежнего узла среди разрешённых нет: слежению не верим
                self.assertNotEqual("flow", self.candidate.last, span)

    def test_sift_returns_on_schedule_after_a_pause_and_on_a_sharp_turn(self):
        calls = []
        real = self.candidate._sift
        self.candidate._sift = lambda *a: calls.append(self.candidate.clock) or real(*a)
        for k in range(60):
            self.step(k, self.frames[2])
        self.assertLess(len(calls), 8)
        self.assertLessEqual(max(np.diff(calls)), SIFT_MOST + 2 * FRAME)
        before = len(calls)
        self.step(60, self.frames[2], at=59 * FRAME + GAP + 0.1)
        self.assertEqual(before + 1, len(calls))
        self.step(0, self.world.view(5.6, 25), at=59 * FRAME + GAP + 0.2)
        self.assertEqual(before + 2, len(calls))

    def test_drift_is_dropped(self):
        """Слежение уехало на 40 точек: ответ всё равно сверен с опорным кадром."""
        for k in range(3):
            self.step(k)
        real = cv2.calcOpticalFlowPyrLK

        def drifting(a, b, points, start, **options):
            after, ok, error = real(a, b, points, start, **options)
            return (after + np.float32([40, 0]) if start is None else after), ok, error
        with patch("bot.gp12_candidate.cv2.calcOpticalFlowPyrLK", drifting):
            self.right(self.step(3), 3)

    def test_bad_input_is_refused(self):
        good = self.frames[0]
        cases = [(None, 1, (), [0]), (good[:100], 1, (), [0]), (good.astype(np.float32), 1, (), [0]), (good, np.nan, (), [0]),
                 (good, 1, [(0, 0, 5)], [0]), (good, 1, [(0, 0, np.nan, 5, 1)], [0]), (good, 1, (), []),
                 (good, 1, (), [12]), (good, 1, (), [-1]), (good, 1, (), [0.5]), (good, 1, None, [0])]
        for case in cases:
            self.assertIsNone(self.candidate.step(*case))
        self.assertIsNotNone(self.candidate.step(good, 2.0, (), [0, 1]))
        self.assertIsNone(self.candidate.step(good, 2.0, (), [0, 1]))      # время не идёт
        with self.assertRaises(ValueError):
            Candidate([good[:100]])


if __name__ == "__main__":
    unittest.main()
