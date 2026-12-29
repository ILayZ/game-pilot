import json
import unittest
import series


def result(*events, reason="session_end", finished=True):
    rows = [dict(event="start", t=0), *events,
            dict(event="series_end", t=10, paused=True, finished=finished, reason=reason)]
    return series.classify([json.loads(s) for s in map(json.dumps, rows)], 0)


class Outcomes(unittest.TestCase):
    def test_causes(self):
        for event, expected in [
            (dict(event="route_end", lost=True), "route_lost"),
            (dict(event="route_end", unresolved=[2]), "unresolved"),
            (dict(event="interaction_failed"), "interaction_failed"),
            (dict(event="hide_failed"), "hide_failed"),
            (dict(event="route_end", over=True), "caught"),
            (dict(event="route_end", done=True), "route_done"),
            (dict(event="mission", complete=True), "mission_completed"),
            (dict(event="follow"), "program_failed")]:
            with self.subTest(expected=expected):
                self.assertEqual(result(dict(event, t=2)).outcome, expected)

    def test_progress(self):
        f = dict(event="follow", place=827)
        self.assertIsNone(result(f, f, reason="time_limit").last_confirmed_node)
        hit = dict(event="interaction_confirmed", node=12)
        r = result(hit, hit, f, dict(event="follow", place=3), reason="time_limit")
        self.assertEqual((r.outcome, r.furthest_node, r.last_place, r.last_confirmed_node),
                         ("time_limit", 827, 3, 12))
        self.assertFalse(r.mission_completed)

    def test_failed_shelter_does_not_end_the_attempt_by_itself(self):
        failed, later = dict(event="hide_failed", t=1), dict(event="follow", t=9, place=500)
        self.assertEqual(result(failed, later, reason="time_limit", finished=None).outcome, "time_limit")
        self.assertEqual(result(failed, finished="exit_not_confirmed").outcome, "hide_failed")

    def test_place_never_found_is_a_lost_route_not_a_program_failure(self):
        self.assertEqual(result(finished="место на маршруте не найдено").outcome, "route_lost")

    def test_invalid(self):
        self.assertEqual(result(dict(event="route_end", done=True)).outcome, "program_failed")
        self.assertEqual(result(dict(event="start", t=1)).outcome, "program_failed")
        self.assertEqual(result(dict(event="interaction_failed"), reason="focus_lost").outcome,
                         "focus_lost")
        self.assertEqual(result(dict(event="hide_failed"), dict(event="route_end", t=2, over=True)).outcome, "caught")
