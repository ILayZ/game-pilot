"""Synthetic schema/guard fixtures only; no gameplay or validation labels."""
import csv
import hashlib
import io
import subprocess
import sys
import unittest

from calibration_coverage import FIELDS, coverage


def row(**overrides):
    record = dict.fromkeys(FIELDS, "")
    record.update(run="20261229_010101", route="b2_to_stairs", route_nodes="811",
                  start_place="0", last_place="170", max_place="171", seconds="10",
                  outcome="caught", series="early", arm="A", main_commit="abcdef0",
                  valid="1", frames="10", frames_published="1", start_room_checked="1")
    record.update(overrides)
    return record


def raw_rows(*rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def report(*rows):
    raw = raw_rows(*rows)
    return coverage(raw, hashlib.sha256(raw).hexdigest(), "b2_to_stairs", 811)


class CoverageTests(unittest.TestCase):
    def test_strata_and_reach(self):
        result = report(row(), row(run="20261229_010102", arm="B"),
                        row(run="20261230_010101"),
                        row(run="20261229_010103", main_commit="abcdef1"))
        self.assertEqual(len(result["strata"]), 4)
        counts = result["strata"][0]["counts"]
        self.assertEqual(counts["estimated_reached_161"], 1)
        self.assertEqual(counts["estimated_reached_176"], 0)
        self.assertEqual(counts["ended_161_175_caught"], 1)
        self.assertFalse(result["config_verified"])
        self.assertFalse(result["holdout_selected"])
        self.assertFalse(result["live_eligible"])

    def test_exclude_invalid_route_and_midstart(self):
        result = report(row(), row(run="20261229_010102", valid="0"),
                        row(run="20261229_010103", route="other"),
                        row(run="20261229_010104", route_nodes="810"),
                        row(run="20261229_010105", start_place="31"))
        self.assertEqual(result["excluded"], {"invalid": 1, "other_route_or_length": 2,
                                               "not_start_proxy": 1})
        self.assertEqual(result["inventory"]["eligible_start_proxy"], 1)

    def test_missing_stratum_not_pooled(self):
        result = report(row(arm=""))
        self.assertEqual(result["strata"], [])
        self.assertEqual(result["inventory"]["unknown_stratum"], 1)

    def test_exact_start_boundary(self):
        result = report(row(start_place="29.99"),
                        row(run="20261229_010102", start_place="30"))
        self.assertEqual(result["inventory"]["eligible_start_proxy"], 1)
        self.assertEqual(result["excluded"]["not_start_proxy"], 1)

    def test_reached_peak_distinct_from_terminal_location(self):
        result = report(row(last_place="175.99", max_place="176"))
        counts = result["strata"][0]["counts"]
        self.assertEqual(counts["estimated_reached_176"], 1)
        self.assertEqual(counts["ended_161_175_caught"], 1)
        for last, peak in (("160.99", "162"), ("176", "177")):
            with self.subTest(last=last, peak=peak):
                counts = report(row(last_place=last, max_place=peak))["strata"][0]["counts"]
                self.assertNotIn("ended_161_175_caught", counts)

    def test_frame_coverage_requires_both_flags(self):
        result = report(row(start_room_checked="0"),
                        row(run="20261229_010102", start_room_checked=""),
                        row(run="20261229_010103", frames_published="0"),
                        row(run="20261229_010104"))
        self.assertEqual(result["inventory"]["frames_published"], 3)
        self.assertEqual(result["inventory"]["frames_start_room_checked"], 1)
        counts = result["strata"][0]["counts"]
        self.assertEqual(counts["published_frames"], 3)
        self.assertEqual(counts["checked_start_frames"], 1)

    def test_whitespace_only_metadata_is_unknown(self):
        for field in ("series", "arm", "main_commit"):
            with self.subTest(field=field):
                result = report(row(**{field: " \t "}))
                self.assertEqual(result["inventory"]["unknown_stratum"], 1)
                self.assertEqual(result["strata"], [])

    def test_invalid_schema_and_field_counts(self):
        header, data = raw_rows(row()).splitlines()
        for raw, error in (
            (header.replace(b"run,", b"id,", 1) + b"\n" + data, "schema"),
            (header + b"\n" + data + b",extra", "fields"),
            (header + b"\n" + data.rsplit(b",", 1)[0], "fields"),
        ):
            with self.subTest(error=error, raw=raw[:50]), self.assertRaisesRegex(ValueError, error):
                coverage(raw, hashlib.sha256(raw).hexdigest(), "b2_to_stairs", 811)

    def test_unknown_outcome_and_recording_coverage(self):
        for overrides, error in (
            ({"outcome": "unknown"}, "outcome"),
            ({"frames_published": ""}, "recording coverage"),
            ({"start_room_checked": "unknown"}, "recording coverage"),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, error):
                report(row(**overrides))

    def test_cli_csv_field_limit_is_clean_error(self):
        raw = raw_rows(row(series="x" * (csv.field_size_limit() + 1)))
        proc = subprocess.run(
            [sys.executable, "-m", "calibration_coverage", "--index", "-",
             "--sha256", hashlib.sha256(raw).hexdigest(), "--route", "b2_to_stairs",
             "--nodes", "811"],
            input=raw, capture_output=True, check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, b"")
        self.assertIn(b"field larger", proc.stderr)
        self.assertNotIn(b"Traceback", proc.stderr)

    def test_bad_digest(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            coverage(raw_rows(row()), "0" * 64, "b2_to_stairs", 811)

    def test_duplicate_run(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            report(row(), row())

    def test_unknown_validity(self):
        with self.assertRaisesRegex(ValueError, "validity"):
            report(row(valid=""))

    def test_nonfinite_and_inconsistent_peak(self):
        for record in (row(max_place="nan"), row(max_place="160")):
            with self.subTest(record=record), self.assertRaises(ValueError):
                report(record)


if __name__ == "__main__":
    unittest.main()
