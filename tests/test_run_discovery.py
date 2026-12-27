import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from det.play_runs import discover, records


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("play_20261231_235959", "play_20270101_000000", "play_20280229_010203",
                     "play_20270229_010203", "play_20260101_250000", "play_20270101_000000_copy",
                     "play_2026", "record_20270101_000000"):
            (self.root / (name + ".jsonl")).touch()
        (self.root / "play_20290101_000000.jsonl").mkdir()

    def test_both_entry_points_without_network_or_frames(self):
        for script in ("pick", "replay"):
            result = subprocess.run([sys.executable, f"det/{script}.py", "--list-runs",
                                     "--runs", str(self.root)], capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.splitlines(), ["20261231_235959", "20270101_000000", "20280229_010203"])

    def test_inclusive_lower_bound(self):
        self.assertEqual([run for run, _ in discover(self.root, "20270101")],
                         ["20270101_000000", "20280229_010203"])

    def test_missing_and_truncated_metadata(self):
        _, log = next(discover(self.root))
        log.write_text('\n{}\nnull\n{"over":true}\n{"frame":', encoding="utf-8")
        self.assertEqual(list(records(log)), [{}, {"over": True}])

    def test_second_run_picks_nothing_new(self):
        from contextlib import chdir
        import runpy
        from unittest.mock import patch
        import cv2
        import numpy as np
        script = Path("det/pick.py").resolve()
        _, log = next(discover(self.root, "2027"))
        folder = log.with_suffix("")
        folder.mkdir()
        log.write_text('{"over": true}\n', encoding="utf-8")
        rng = np.random.default_rng(0)
        for i in range(40):
            tiles = rng.integers(0, 256, (6, 10, 3), np.uint8)
            tiles[..., 0] = 0                        # насыщенный цвет, как в игре
            cv2.imwrite(str(folder / f"{i:03}.jpg"), cv2.resize(tiles, (1152, 720), interpolation=cv2.INTER_NEAREST))
        counts = []
        with chdir(self.root), patch("sys.argv", ["pick.py", "--runs", str(self.root)]), \
                patch("bot.reflex.playing", return_value=True), patch("builtins.print"):
            for _ in range(2):
                runpy.run_path(str(script))
                counts.append(len(list((self.root / "det/images").iterdir())))
        self.assertEqual(counts, [6, 6])

    def test_existing_selection_and_corrections_are_untouched(self):
        from contextlib import chdir
        import runpy
        from unittest.mock import patch
        script = Path("det/pick.py").resolve()
        run, log = next(discover(self.root, "2027"))
        folder = log.with_suffix("")
        folder.mkdir()
        images = self.root / "det/images"
        images.mkdir(parents=True)
        fix = images.parent / "fix.json"
        fix.write_text('{"existing": []}')
        for i in range(25):
            (folder / f"{i}.jpg").touch()
            (images / f"{run}_{i}.jpg").write_bytes(b"labelled")
        with (chdir(self.root), patch("sys.argv", ["pick.py", "--runs", str(self.root)]),
              patch("cv2.imwrite") as write, patch("builtins.print")):
            runpy.run_path(str(script))
            write.assert_not_called()
        self.assertEqual(fix.read_text(), '{"existing": []}')
        self.assertTrue(all(f.read_bytes() == b"labelled" for f in images.iterdir()))
