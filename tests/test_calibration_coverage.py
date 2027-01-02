"""Synthetic schema/guard fixtures only; no gameplay or validation labels."""
import csv
import hashlib
import io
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
