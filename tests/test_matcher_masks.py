"""Место узнаём по миру: надпись «Нажать E» и лицо робота вплотную везде одинаковые."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from bot.games.fnaf import PROFILE, close_face
from bot.route import ENOUGH, SIZE, Matcher, Node, Route


def place(seed, low=40):
    """Нарисованное место: у каждого seed своё."""
    rng = np.random.default_rng(seed)
    image = np.full(SIZE[::-1], low, np.uint8)
    for _ in range(90):
        x, y = int(rng.integers(0, SIZE[0])), int(rng.integers(0, SIZE[1]))
        cv2.rectangle(image, (x, y), (x + int(rng.integers(5, 26)), y + int(rng.integers(5, 26))), int(rng.integers(50, 95)), -1)
    return image


def with_hint(image):
    image = image.copy()
    for dx in 0, 1:
        cv2.putText(image, "Press E Hide xkqRw", (212 + dx, 253), cv2.FONT_HERSHEY_SIMPLEX, .5, 255, 1)
    return image


def with_face(image, rim=False):
    image = image.copy()
    cv2.ellipse(image, (255, 140), (125, 190), 0, 0, 360, 235, -1)
    for x, y in (205, 110), (325, 145):
        cv2.ellipse(image, (x, y), (24, 36), 10, 0, 360, 30, -1)
        cv2.circle(image, (x + 5, y - 9), 6, 150, -1)
    if rim:                                  # глаз слился с обводкой, как при повёрнутой голове
        cv2.ellipse(image, (203, 112), (23, 49), 5, 0, 360, 30, -1)
    for i in range(14):                      # швы и тени лица: приметы, одинаковые в любом месте
        cv2.line(image, (200 + 9 * i, 215), (190 + 9 * i + 5 * (i % 3), 250 + 4 * (i % 4)), 170, 2)
    return image


def points(matcher, a, b):
    found = matcher.compare(matcher.features(a), matcher.features(b))
    return found[0] if found else 0


class MatcherMasks(unittest.TestCase):
    def setUp(self):
        self.plain = Matcher(ignore=PROFILE.overlay)
        self.fnaf = Matcher(PROFILE.fov, PROFILE.overlay, PROFILE.messages, PROFILE.hint, PROFILE.hide)

    def test_same_hint_in_different_places_is_not_a_match(self):
        a, b = with_hint(place(1)), with_hint(place(2))
        self.assertGreaterEqual(points(self.plain, a, b), ENOUGH)     # так бот и ошибался
        self.assertLess(points(self.fnaf, a, b), ENOUGH)

    def test_same_face_in_different_places_is_not_a_match(self):
        a, b = with_face(place(1)), with_face(place(2))
        self.assertGreaterEqual(points(self.plain, a, b), ENOUGH)
        self.assertLess(points(self.fnaf, a, b), ENOUGH)

    def test_same_place_is_still_recognised_behind_them(self):
        for cover in with_hint, with_face:
            self.assertGreaterEqual(points(self.fnaf, cover(place(1)), place(1)), ENOUGH)

    def test_face_is_found_only_when_there_is_one(self):
        self.assertIsNotNone(close_face(with_face(place(1))))
        self.assertIsNotNone(close_face(with_face(place(1), rim=True)))
        for image in (place(1), np.zeros(SIZE[::-1], np.uint8), np.full(SIZE[::-1], 255, np.uint8)):
            self.assertIsNone(close_face(image))
        lamp = place(1)
        cv2.rectangle(lamp, (200, 0), (330, 300), 255, -1)            # белая колонна без глаз
        self.assertIsNone(close_face(lamp))

    def test_plain_holes_in_a_bright_wall_are_not_eyes_and_do_not_crash(self):
        for corners in range(3, 9):
            wall = np.full(SIZE[::-1], 50, np.uint8)
            cv2.rectangle(wall, (90, 40), (450, 300), 230, -1)
            for x in 180, 340:
                turn = 2 * np.pi * np.arange(corners) / corners
                cv2.fillPoly(wall, [np.int32(np.stack([x + 40 * np.cos(turn), 140 + 40 * np.sin(turn)], 1))], 25)
            if corners < 5:                       # от пяти углов дыра почти круглая, её можно принять за глаз
                self.assertIsNone(close_face(wall), corners)
            self.fnaf.features(wall)

    def test_degenerate_ellipse_is_skipped(self):
        for axes in (0.0, 0.0), (float("nan"), 40.0), (0.0, 40.0):
            with mock.patch("bot.games.fnaf.cv2.fitEllipse", return_value=((200.0, 100.0), axes, 0.0)):
                self.assertIsNone(close_face(with_face(place(1))))

    def test_features_cached_with_other_masks_are_not_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            Route.save(folder, [Node(frozenset({"w"}), 0, None, with_hint(place(1)))])
            old, new = Route(folder, self.plain), Route(folder, self.fnaf)
            self.assertLess(len(new.nodes[0].features[0]), len(old.nodes[0].features[0]))
            self.assertEqual(old.signature, new.signature)            # память об укрытиях остаётся
            with mock.patch.object(Matcher, "features", side_effect=AssertionError("приметы уже сохранены")):
                Route(folder, self.plain), Route(folder, self.fnaf)   # в серии варианты чередуются

    def test_changed_masks_need_new_features(self):
        args = PROFILE.fov, PROFILE.overlay, PROFILE.messages, PROFILE.hint, PROFILE.hide
        for name in "MASKS", "HINT_MARGIN":
            with mock.patch(f"bot.route.{name}", 99):
                self.assertNotEqual(Matcher(*args).version, self.fnaf.version)
                self.assertEqual(Matcher(*args, cover=False).version, Matcher(*args[:3], cover=False).version)

    def test_message_areas_are_part_of_the_version(self):
        self.assertNotEqual(Matcher(messages=((0, 0, .5, .5),)).version, Matcher().version)

    def test_features_saved_before_versions_are_dropped(self):
        with tempfile.TemporaryDirectory() as folder:
            Route.save(folder, [Node(frozenset({"w"}), 0, None, place(1))])
            key = hashlib.md5((Path(folder) / "0000.jpg").read_bytes()).hexdigest()
            np.savez(Path(folder) / "cache.npz", **{key + "p": np.zeros((1, 2)), key + "d": np.zeros((1, 128))})
            Route(folder, self.fnaf)
            with np.load(Path(folder) / "cache.npz") as saved:
                self.assertEqual(sorted(saved.files), sorted(key + self.fnaf.version + part for part in "pd"))

    def test_cover_off_keeps_the_old_features(self):
        off = Matcher(PROFILE.fov, PROFILE.overlay, PROFILE.messages, PROFILE.hint, PROFILE.hide, cover=False)
        old = Matcher(PROFILE.fov, PROFILE.overlay, PROFILE.messages)
        for image in with_hint(place(1)), with_face(place(1)):
            np.testing.assert_array_equal(off.features(image)[0], old.features(image)[0])


if __name__ == "__main__":
    unittest.main()
