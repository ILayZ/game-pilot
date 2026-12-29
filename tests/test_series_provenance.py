"""GP-35: all assets and A/B results here are invented, never game files."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import series
from tests.test_series import Backend


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name) / "repo"
        self.repo.mkdir()
        self.out = Path(self.tmp.name) / "series"
        self.route = self.repo / "routes" / "fiction"
        self.route.mkdir(parents=True)
        self.games = self.repo / "bot" / "games"
        self.games.mkdir(parents=True)
        self.config = series.Config((), ("--alarm-hide",), 2, 1., "routes/fiction")
        (self.repo / ".gitignore").write_text("routes/\n*.onnx\n", encoding="utf-8")
        (self.repo / "play.py").write_text("# invented code\n", encoding="utf-8")
        (self.route / "route.json").write_text("[]", encoding="utf-8")
        (self.route / "0000.jpg").write_bytes(b"not a real JPEG")
        (self.route / "dodges.json").write_text("{}", encoding="utf-8")
        for name in ("hide", "key_e", "exit", "pause", "over", "done"):
            (self.games / f"fnaf_{name}.png").write_bytes(b"fake template")
        self.git("init", "-q")
        self.git("add", ".")
        self.git("-c", "user.name=GP35", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.repo), *args]).decode().strip()

    def capture(self):
        from bot.series_provenance import capture
        return capture(self.repo, self.config)

    def run_series(self, backend=None, **kw):
        return series.run(self.out, self.config, backend or Backend(), fingerprint=self.capture, **kw)

    def test_receipt_records_missing_then_model_appearance_blocks(self):
        self.run_series(between_stop=lambda: True)
        receipt = series.read_json(self.out / "series.json")
        self.assertEqual(receipt["version"], 2)
        data = receipt["provenance"]
        self.assertEqual(data["code"]["sha"], self.git("rev-parse", "HEAD"))
        self.assertFalse(data["code"]["dirty"])
        self.assertEqual(data["model"]["state"], "missing")
        (self.games / "fnaf_enemies.onnx").write_bytes(b"fake weight")
        backend = Backend()
        with self.assertRaisesRegex(ValueError, "model"):
            self.run_series(backend)
        self.assertFalse(backend.calls)
        self.assertEqual(receipt, series.read_json(self.out / "series.json"))

    def test_same_path_changed_route_template_and_dirty_code(self):
        self.run_series(between_stop=lambda: True)
        for path, section in ((self.route / "0000.jpg", "route"),
                              (self.games / "fnaf_hide.png", "templates"),
                              (self.repo / "play.py", "code")):
            with self.subTest(section=section):
                original = path.read_bytes()
                path.write_bytes(original + b"different bytes")
                with self.assertRaisesRegex(ValueError, section):
                    self.run_series()
                path.write_bytes(original)

    def test_dirty_receipt_still_detects_second_edit(self):
        path = self.repo / "play.py"
        path.write_text("# dirty 1", encoding="utf-8")
        self.run_series(between_stop=lambda: True)
        self.assertTrue(series.read_json(self.out / "series.json")["provenance"]["code"]["dirty"])
        path.write_text("# dirty 2", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "code"):
            self.run_series()

    def test_old_manifest_and_missing_manifest_with_data_are_read_only(self):
        self.out.mkdir()
        legacy = self.config.as_json()
        path = self.out / "series.json"
        series.atomic_json(path, legacy)
        backend = Backend()
        with self.assertRaisesRegex(ValueError, "legacy"):
            self.run_series(backend)
        self.assertFalse(backend.calls)
        self.assertEqual(series.read_json(path), legacy)
        path.unlink()
        (self.out / "pending").mkdir()
        (self.out / "pending" / "existing").mkdir()
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.run_series(backend)
        self.assertFalse(path.exists())

    def test_incompatible_resume_does_not_recover_pending(self):
        self.run_series(between_stop=lambda: True)
        receipt = series.read_json(self.out / "series.json")
        pending = self.out / "pending" / "000001"
        pending.mkdir()
        series.atomic_json(pending / "attempt.json", dict(version=2, slot=0, sequence=1, arm="A", fingerprint=receipt["fingerprint"]))
        (self.route / "route.json").write_text("[{}]", encoding="utf-8")
        backend = Backend()
        with patch.object(backend, "recover_pending", side_effect=AssertionError("must not touch pending")):
            with self.assertRaisesRegex(ValueError, "route"):
                self.run_series(backend)
        self.assertTrue(pending.exists())

    def test_interrupted_startup_recovers_original_slot(self):
        self.run_series(between_stop=lambda: True)
        receipt = series.read_json(self.out / "series.json")
        pending = self.out / "pending" / "000001"
        pending.mkdir()
        series.atomic_json(pending / "attempt.json", dict(version=2, slot=0, sequence=1, arm="A", fingerprint=receipt["fingerprint"]))
        backend = Backend()
        result = self.run_series(backend, between_stop=lambda: len(backend.calls) >= 1)
        self.assertEqual(backend.calls, [()])
        self.assertEqual(result["paired"]["complete_pairs"], 0)
        self.assertEqual(result["paired"]["incomplete_pairs"], 2)
        self.assertEqual(result["paired"]["technical_attempts"], 1)
        self.assertTrue((self.out / "disrupted" / "000001" / "result.json").exists())

    def test_mutation_during_attempt_never_consumes_slot(self):
        backend = Backend()
        old = backend.run_attempt
        def changed(folder, flags, minutes):
            value = old(folder, flags, minutes)
            (self.route / "route.json").write_text("[{}]", encoding="utf-8")
            return value
        backend.run_attempt = changed
        result = self.run_series(backend)
        self.assertEqual(result["reason"], "provenance_changed")
        self.assertEqual(result["completed_slots"], 0)
        self.assertEqual(len(backend.calls), 1)

    def test_route_snapshot_separates_mutating_learning(self):
        from bot.series_provenance import snapshot_route
        original = self.capture()["route"]
        a, b = self.repo / "copy-a", self.repo / "copy-b"
        snapshot_route(self.route, a, original)
        (a / "dodges.json").write_text('{"4":1}', encoding="utf-8")
        snapshot_route(self.route, b, original)
        self.assertEqual((b / "dodges.json").read_text(encoding="utf-8"), "{}")
        self.assertEqual((self.route / "dodges.json").read_text(encoding="utf-8"), "{}")

    def test_result_receipt_cannot_be_swapped_between_slots(self):
        self.run_series()
        a = self.out / "valid" / "000001" / "result.json"
        b = self.out / "valid" / "000002" / "result.json"
        a.write_bytes(b.read_bytes())
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.run_series()

    def test_paired_report_uses_actual_ab_ba_slots_and_unknowns(self):
        backend = Backend()
        results = iter([
            series.AttemptResult("caught", paused=True, furthest_node=900, last_confirmed_node=4, mission_completed=False),
            series.AttemptResult("mission_completed", paused=True, furthest_node=2, last_confirmed_node=8, mission_completed=True),
            series.AttemptResult("route_lost", paused=True, furthest_node=300),
            series.AttemptResult("time_limit", paused=True, furthest_node=400, last_confirmed_node=6, mission_completed=False),
        ])
        backend.run_attempt = lambda *_: next(results)
        report = self.run_series(backend)["paired"]
        self.assertEqual(report["complete_pairs"], 2)
        self.assertEqual([x["order"] for x in report["pairs"]], ["AB", "BA"])
        self.assertEqual(report["mission"]["B_only"], 1)
        self.assertEqual(report["mission"]["unknown"], 1)
        self.assertEqual(report["progress"]["B_higher"], 1)
        self.assertEqual(report["progress"]["unknown"], 1)
        self.assertEqual(report["mission"]["B_minus_A_bounds"], [0.5, 1.0])
        self.assertEqual(series.read_report(self.out)["paired"], report)

    def test_model_bytes_and_manifest_tamper_rejected(self):
        model = self.games / "fnaf_enemies.onnx"
        model.write_bytes(b"synthetic A")
        self.run_series(between_stop=lambda: True)
        path = self.out / "series.json"
        receipt = series.read_json(path)
        self.assertEqual(receipt["provenance"]["model"]["state"], "present")
        model.write_bytes(b"synthetic B")
        with self.assertRaisesRegex(ValueError, "model"):
            self.run_series()
        model.write_bytes(b"synthetic A")
        receipt["provenance"]["code"]["dirty"] = True
        series.atomic_json(path, receipt)
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            self.run_series()

    def test_abandoned_preparation_and_result_written_before_rename(self):
        self.run_series(between_stop=lambda: True)
        manifest = series.read_json(self.out / "series.json")
        preparing = self.out / "pending" / ".000001.preparing"
        preparing.mkdir()
        (preparing / "unfinished").write_bytes(b"recover me")
        pending = self.out / "pending" / "000001"
        pending.mkdir()
        row = dict(version=2, slot=0, sequence=1, arm="A", fingerprint=manifest["fingerprint"])
        series.atomic_json(pending / "attempt.json", row)
        series.atomic_json(pending / "result.json", series._result_json(
            series.AttemptResult("caught", paused=True, mission_completed=False), row))
        backend = Backend()
        result = self.run_series(backend, between_stop=lambda: True)
        self.assertEqual(result["completed_slots"], 1)
        self.assertEqual(backend.calls, [])
        self.assertTrue((self.out / "valid" / "000001" / "result.json").exists())
        self.assertEqual(len(list((self.out / "abandoned-preparations").iterdir())), 1)

    def test_report_command_reads_without_game_and_leaves_files_unchanged(self):
        import sys
        self.run_series(between_stop=lambda: True)
        before = {p.relative_to(self.out): p.read_bytes() for p in self.out.rglob("*") if p.is_file()}
        output = subprocess.check_output([sys.executable, "-X", "utf8", str(series.ROOT / "series.py"),
                                          "--report", str(self.out)])
        self.assertEqual(json.loads(output)["paired"]["incomplete_pairs"], 2)
        after = {p.relative_to(self.out): p.read_bytes() for p in self.out.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_startup_orphan_manifest_is_preserved(self):
        self.out.mkdir()
        (self.out / "series.json.tmp").write_bytes(b"partial manifest")
        (self.out / "abandoned-manifest.123.tmp").write_bytes(b"earlier crash")
        self.run_series(between_stop=lambda: True)
        self.assertEqual(len(list(self.out.glob("abandoned-manifest.*.tmp"))), 2)
        self.assertTrue((self.out / "series.json").exists())

    def test_pending_recovery_without_pause_stops(self):
        self.run_series(between_stop=lambda: True)
        manifest = series.read_json(self.out / "series.json")
        pending = self.out / "pending" / "000001"
        pending.mkdir()
        series.atomic_json(pending / "attempt.json", dict(version=2, slot=0, sequence=1, arm="A",
                                                           fingerprint=manifest["fingerprint"]))
        backend = Backend()
        backend.ensure_paused = lambda: False
        result = self.run_series(backend)
        self.assertEqual(result["reason"], "pause_unverified")
        self.assertEqual(backend.calls, [])
        self.assertEqual(result["completed_slots"], 0)

    def test_changed_result_payload_rejected(self):
        self.run_series()
        path = self.out / "valid" / "000001" / "result.json"
        value = series.read_json(path)
        value["last_confirmed_node"] = 99
        series.atomic_json(path, value)
        with self.assertRaisesRegex(ValueError, "result receipt: fingerprint mismatch"):
            series.read_report(self.out)

    def test_pair_breaker_comparison_requires_consistent_ids(self):
        backend=Backend()
        results=iter([
            series.AttemptResult("caught",paused=True,breakers=0,breaker_ids=[]),
            series.AttemptResult("caught",paused=True,breakers=1,breaker_ids=("breaker_1",)),
            series.AttemptResult("time_limit",paused=True,breakers=2,breaker_ids=("breaker_1",)),
            series.AttemptResult("time_limit",paused=True,breakers=1,breaker_ids=("breaker_1",))
        ])
        backend.run_attempt=lambda *_:next(results)
        report=self.run_series(backend)["paired"]
        self.assertEqual(report["breaker_progress"]["B_higher"],1)
        self.assertEqual(report["breaker_progress"]["unknown"],1)
        self.assertIsNone(report["pairs"][1]["B"]["confirmed_breaker_ids"])
        self.assertEqual(report["pairs"][0]["B_minus_A_confirmed_breakers"],1)

    def test_mutation_between_attempts_preserves_prior_slot_and_summary(self):
        backend=Backend()
        def between():
            if backend.calls:
                (self.route/"route.json").write_text("[{}]", encoding="utf-8")
            return False
        result=self.run_series(backend,between_stop=between)
        self.assertEqual(result["reason"],"provenance_changed")
        self.assertEqual(result["completed_slots"],1)
        self.assertEqual(len(backend.calls),1)
        self.assertEqual(series.read_report(self.out)["completed_slots"],1)

    def _raw_breaker_pair(self, name, snapshots, final_snapshot=None):
        """Raw play rows -> classifier -> persisted series -> read-only report."""
        def classify_snapshots(items, final=None):
            events = [dict(event="start", t=0)]
            events.extend(dict(event="mission", t=i+1, complete=False, **fields)
                          for i,fields in enumerate(items))
            end = dict(event="route_end", t=len(items)+2, over=True)
            if final is not None:
                end["mission"] = dict(complete=False, **final) if isinstance(final,dict) else final
            events += [end, dict(event="series_end", t=len(items)+3, paused=True)]
            # Verify real JSON array/object semantics; no handcrafted result.
            return series.classify(json.loads(json.dumps(events)),0)
        a = classify_snapshots([dict(breakers=0,ids=[])])
        b = classify_snapshots(snapshots,final_snapshot)
        self.assertEqual((a.outcome,b.outcome),("caught","caught"))
        self.out = Path(self.tmp.name) / ("series-" + name)
        backend = Backend()
        values = iter((a,b))
        def attempt(folder,flags,minutes):
            backend.calls.append(tuple(flags))
            return next(values)
        backend.run_attempt=attempt
        report=self.run_series(backend,between_stop=lambda:len(backend.calls)==2)
        replay=series.read_report(self.out)
        self.assertEqual(report["paired"],replay["paired"])
        self.assertEqual(report["paired"]["complete_pairs"],1)
        return report["paired"],report["summary"]

    def test_raw_malformed_breaker_snapshots_never_gain_progress(self):
        for name,invalid in (
                ("duplicate",dict(breakers=1,ids=["breaker_1","breaker_1"])),
                ("fraction",dict(breakers=1.8,ids=["breaker_1"])),
                ("float-integer",dict(breakers=1.0,ids=["breaker_1"])),
                ("out-of-range",dict(breakers=4,ids=["breaker_1","breaker_2","breaker_3"])),
                ("negative",dict(breakers=-1,ids=[])),
                ("foreign-id",dict(breakers=1,ids=["breaker_1","invalid"])),
                ("bool",dict(breakers=True,ids=["breaker_1"])),
                ("wrong-count",dict(breakers=2,ids=["breaker_1"])),
                ("no-ids",dict(breakers=0)),
                ("bad-empty",dict(breakers=0,ids=["invalid"])),
                ("missing-count",dict(ids=["breaker_1"])),
                ("non-list",dict(breakers=1,ids="breaker_1")),
                ("non-string",dict(breakers=1,ids=[["breaker_1"]]))):
            with self.subTest(name=name):
                paired,summary=self._raw_breaker_pair(name,[invalid])
                pair=paired["pairs"][0]
                self.assertIsNone(pair["B"]["confirmed_breaker_ids"])
                self.assertIsNone(pair["B_minus_A_confirmed_breakers"])
                self.assertEqual(paired["breaker_progress"]["unknown"],1)
                self.assertEqual(summary["B"]["breaker_ids"],{})
                self.assertEqual(summary["B"]["breaker_ids_unknown"],1)

    def test_raw_breaker_snapshot_history_repeated_or_malformed(self):
        zero=dict(breakers=0,ids=[])
        one=dict(breakers=1,ids=["breaker_1"])
        two=dict(breakers=2,ids=["breaker_1","breaker_2"])
        malformed=dict(breakers=1,ids=["breaker_1","breaker_1"])
        for name,rows,end in (
                ("early-malformed",[malformed,one],one),
                ("middle-malformed",[zero,malformed,one],one),
                ("late-malformed",[zero,one],malformed),
                ("regression",[one,zero],zero),
                ("conflicting-id",[one,dict(breakers=1,ids=["breaker_2"])],None),
                ("missing-id-history",[dict(breakers=0),one],one),
                ("missing-fields-history",[{},one],one),
                ("bad-end-shape",[zero,one],["invalid"])):
            with self.subTest(name=name):
                paired,summary=self._raw_breaker_pair(name,rows,end)
                self.assertIsNone(paired["pairs"][0]["B_minus_A_confirmed_breakers"])
                self.assertEqual(paired["breaker_progress"]["unknown"],1)
                self.assertEqual(summary["B"]["breaker_ids"],{})
                self.assertEqual(summary["B"]["breaker_ids_unknown"],1)
        paired,summary=self._raw_breaker_pair("legitimate-repeated",[zero,one,one,two],two)
        self.assertEqual(paired["pairs"][0]["B_minus_A_confirmed_breakers"],2)
        self.assertEqual(paired["pairs"][0]["B"]["confirmed_breaker_ids"],["breaker_1","breaker_2"])
        self.assertEqual(paired["breaker_progress"]["B_higher"],1)
        self.assertEqual(summary["B"]["breaker_ids"],{"breaker_1":1,"breaker_2":1})

    def test_simultaneous_caught_and_complete_is_not_a_valid_success(self):
        rows = [dict(event="start", t=0), dict(event="mission", t=1, complete=True),
                dict(event="route_end", t=2, over=True), dict(event="series_end", t=3, paused=True)]
        result = series.classify(rows, 0)
        self.assertEqual(result.outcome, "program_failed")
        self.assertIsNot(result.mission_completed, True)
        rows[2] = dict(event="mission", t=2, complete=False)
        self.assertEqual(series.classify(rows, 0).outcome, "program_failed")


if __name__ == "__main__":
    unittest.main()
