"""GP-28: fake processes, frames and journals, never access a game."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import series


class Backend:
    def __init__(self, outcomes=()):
        self.outcomes = list(outcomes)
        self.calls = []
        self.stop = False

    def stop_requested(self):
        return self.stop

    def run_attempt(self, folder, flags, minutes):
        self.calls.append(tuple(flags))
        outcome = self.outcomes.pop(0) if self.outcomes else "time_limit"
        if outcome == "f9":
            self.stop = True
        return series.AttemptResult(outcome, seconds=4., furthest_node=10., breakers=1,
                                    paused=True)

    def recover_pending(self, folder):
        return True

    def ensure_paused(self):
        return True


def fixture_fingerprint():
    return dict(schema=2, code={}, route={}, model={"state":"missing"}, templates={},
                settings="fake", runtime={})


class SeriesTest(unittest.TestCase):
    def config(self, pairs=3):
        return series.Config(tuple(), ("--alarm-hide",), pairs, 8.)

    def test_ab_ba_ab_and_resume_after_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            backend = Backend()
            # Stop after two valid attempts; resume without repeating them.
            stop = lambda: len(backend.calls) >= 2
            series.run(root, self.config(), backend, fingerprint=fixture_fingerprint, between_stop=stop)
            self.assertEqual(backend.calls, [(), ("--alarm-hide",)])
            resumed = Backend()
            result = series.run(root, self.config(), resumed, fingerprint=fixture_fingerprint)
            self.assertEqual(resumed.calls, [("--alarm-hide",),(),(),("--alarm-hide",)])
            self.assertEqual(result["summary"]["A"]["n"], 3)
            self.assertEqual(result["summary"]["B"]["n"], 3)
            self.assertEqual(len(list((root/"valid").iterdir())), 6)

    def test_focus_loss_repeats_same_slot_and_is_not_counted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            backend = Backend(["focus_lost","caught","route_lost"])
            result = series.run(root, self.config(1), backend, fingerprint=fixture_fingerprint)
            self.assertEqual(backend.calls, [(),(),("--alarm-hide",)])
            self.assertEqual(result["summary"]["A"]["n"], 1)
            self.assertEqual(len(list((root/"disrupted").iterdir())), 1)

    def test_three_disruptions_stop_series(self):
        with tempfile.TemporaryDirectory() as folder:
            backend = Backend(["focus_lost","reload_failed","program_failed"])
            result = series.run(Path(folder), self.config(), backend, fingerprint=fixture_fingerprint)
            self.assertEqual(backend.calls, [(),(),()])
            self.assertEqual(result["reason"], "three_disruptions")
            self.assertEqual(result["summary"]["A"]["n"], 0)

    def test_three_losses_in_the_start_room_stop_series(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            backend = Backend(["route_lost","focus_lost","stuck","route_lost"])
            result = series.run(root, self.config(), backend, fingerprint=fixture_fingerprint)
            self.assertEqual((result["reason"], len(backend.calls)), ("lost_at_start", 4))
            again = Backend()                       # без проверки человеком серия не продолжается
            self.assertEqual(series.run(root, self.config(), again, fingerprint=fixture_fingerprint)["reason"], "lost_at_start")
            self.assertFalse(again.calls)
            self.assertEqual(series.run(root, self.config(), again, fingerprint=fixture_fingerprint, reset_retries=True)["reason"], "complete")

    def test_losses_further_on_or_not_in_a_row_do_not_stop_series(self):
        with tempfile.TemporaryDirectory() as folder:
            backend = Backend(["route_lost","route_lost","caught","route_lost","route_lost","caught"])
            self.assertEqual(series.run(Path(folder), self.config(), backend, fingerprint=fixture_fingerprint)["reason"], "complete")
        far = [({}, series.AttemptResult("route_lost", furthest_node=150., seen_node=150., paused=True))] * 5
        self.assertEqual(series._start_losses(far), 0)

    def test_place_counted_by_steps_is_not_progress(self):
        rows = [dict(event="start",t=0), dict(event="follow",t=1,place=4.,points=30), dict(event="follow",t=9,place=35.,points=None),
                dict(event="route_end",t=12,lost=True,place=4.), dict(event="series_end",end_t=12,paused=True)]
        r = series.classify(rows, 0)
        self.assertEqual((r.outcome, r.furthest_node, r.seen_node), ("route_lost", 35., 4.))
        self.assertEqual(series._start_losses([({}, r)] * 3), 3)

    def test_f9_marks_current_attempt_disrupted_and_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            backend = Backend(["f9"])
            result = series.run(Path(folder),self.config(),backend,fingerprint=fixture_fingerprint)
            self.assertEqual(result["reason"],"f9")
            self.assertEqual(result["summary"]["A"]["n"],0)
            self.assertEqual(len(backend.calls),1)
            resumed = Backend()
            series.run(Path(folder),self.config(),resumed,fingerprint=fixture_fingerprint,between_stop=lambda: bool(resumed.calls))
            self.assertEqual(resumed.calls,[()])

    def test_stop_file_and_time_cutoff_admit_no_new_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            for i,reason in enumerate(("stop_file","until")):
                backend = Backend()
                result = series.run(Path(folder)/str(i), self.config(), backend, fingerprint=fixture_fingerprint,
                                    between_stop=lambda: reason=="stop_file",
                                    time_over=lambda: reason=="until")
                self.assertEqual(result["reason"],reason)
                self.assertFalse(backend.calls)

    def test_config_cannot_change_mid_series(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            series.run(path,self.config(),Backend(),fingerprint=fixture_fingerprint,between_stop=lambda: True)
            with self.assertRaises(ValueError):
                series.run(path,self.config(4),Backend(),fingerprint=fixture_fingerprint)

    def test_pending_attempt_is_quarantined_on_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            config=self.config(1)
            series.run(root,config,Backend(),fingerprint=fixture_fingerprint,between_stop=lambda: True)
            pending=root/"pending"/"000001"
            pending.mkdir()
            series.atomic_json(pending/"attempt.json",dict(version=2,sequence=1,slot=0,arm="A", fingerprint=series.read_json(root/"series.json")["fingerprint"]))
            backend=Backend()
            result=series.run(root,config,backend,fingerprint=fixture_fingerprint)
            self.assertEqual(backend.calls,[(),("--alarm-hide",)])
            self.assertEqual(len(list((root/"disrupted").iterdir())),1)
            self.assertEqual(result["summary"]["A"]["n"],1)


class OptionsTest(unittest.TestCase):
    def test_route_is_part_of_the_series_and_reaches_the_bot(self):
        config = series.Config((), (), 1, 1., "routes/b2")
        self.assertEqual(config.as_json()["route"], "routes/b2")
        self.assertEqual(series.Config((), (), 1, 1.).as_json()["route"], "routes/west_arcade")

    def test_until_already_passed_today_means_tomorrow(self):
        now = series.datetime(2026, 12, 28, 23, 50)
        self.assertEqual(series.until("00:30", now), series.datetime(2026, 12, 29, 0, 30))
        self.assertEqual(series.until("23:55", now), series.datetime(2026, 12, 28, 23, 55))


class JournalTest(unittest.TestCase):
    def test_stillness_requires_90_continuous_non_exempt_seconds(self):
        image=np.random.default_rng(42).integers(0,255,(200,320,3),dtype=np.uint8)
        m=series.Stuck()
        for i in range(90):
            self.assertFalse(m.observe(i,image,False))
        self.assertTrue(m.observe(90,image,False))
        for label in ("hidden","taught_wait","mission_wait"):
            with self.subTest(label=label):
                m=series.Stuck()
                for i in range(130):
                    self.assertFalse(m.observe(i,image,True))
                for i in range(130,220):
                    self.assertFalse(m.observe(i,image,False))
                self.assertTrue(m.observe(220,image,False))

    def test_journal_exemptions_and_classification(self):
        s=series.JournalState()
        s.feed(dict(event="hide_start",t=1.))
        self.assertTrue(s.exempt)
        s.feed(dict(event="hide_left",t=2.))
        self.assertFalse(s.exempt)
        s.feed(dict(event="wait_start",t=3.))
        self.assertTrue(s.exempt)
        s.feed(dict(event="wait_end",t=4.))
        s.feed(dict(event="follow",t=5.,place=11.,taught_wait=True))
        self.assertTrue(s.exempt)
        s.feed(dict(event="follow",t=6.,place=13.,taught_wait=False))
        self.assertFalse(s.exempt)
        rows=[dict(event="start",t=0.),dict(event="follow",t=2.,place=12.),
              dict(event="mission",t=3.,breakers=1),dict(event="route_end",t=4.,place=8.,done=True),
              dict(event="series_end",t=4.2,reason="session_end",paused=True)]
        r=series.classify(rows,0)
        self.assertEqual((r.outcome,r.seconds,r.furthest_node,r.breakers),("route_done",4.,12.,1))
        self.assertEqual(series.classify(rows,1).outcome,"program_failed")
        self.assertEqual(series.classify(rows[:-1],0).outcome,"program_failed")
        self.assertEqual(series.classify(rows,0,forced="focus_lost").outcome,"focus_lost")

    def test_zero_and_one_attempt_summary_is_inconclusive(self):
        empty=series.summarize([])
        self.assertEqual(empty["A"]["n"],0)
        self.assertIsNone(empty["A"]["median_seconds"])
        one=series.summarize([("A",series.AttemptResult("caught",seconds=3.,furthest_node=5.,breakers=0,paused=True))])
        self.assertEqual(one["A"]["n"],1)
        self.assertEqual(one["A"]["median_seconds"],3.)
        self.assertIn("победитель не объявляется",one["interpretation"].lower())

    def test_flag_parser_cannot_override_route_or_execution(self):
        self.assertEqual(series.arm_flags("--alarm-hide --smooth"),("--alarm-hide","--smooth"))
        self.assertEqual(series.arm_flags("--no-smooth"),("--no-smooth",))
        for bad in ("--smooth --no-smooth","--route somewhere","--turn-test","--minutes 1","--control","--series-log x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                series.arm_flags(bad)

    def test_literal_quoted_arm_cli_normalization(self):
        self.assertEqual(series.normalize_arms(["--a","","--b","--alarm-hide","--pairs","10"]),
                         ["--a=","--b=--alarm-hide","--pairs","10"])


class LiveAdapterTest(unittest.TestCase):
    def make_backend(self):
        from bot.series_live import LiveBackend
        from unittest.mock import Mock
        backend=LiveBackend.__new__(LiveBackend)
        backend.root=series.ROOT
        backend.route="routes/test"
        backend.stopped=False
        backend.needs_release=False
        backend.window=Mock()
        backend.window.focused.return_value=True
        backend.eyes=Mock()
        backend.eyes.paused.return_value=False
        backend.window.grab.return_value=np.random.default_rng(42).integers(
            20,200,(200,320,3),dtype=np.uint8)
        return backend

    def test_owned_child_1fps_and_f9_cooperative_stop(self):
        from unittest.mock import patch,Mock
        from bot.series_live import JournalTail
        for halt in (False,True):
            with self.subTest(halt=halt), tempfile.TemporaryDirectory() as folder:
                root=Path(folder)
                backend=self.make_backend()
                clock=[0.]
                backend.stop_requested=lambda: halt and clock[0]>=.2
                child=Mock(returncode=0)
                def poll():
                    return 0 if (root/"stop").exists() or clock[0]>=2.4 else None
                child.poll.side_effect=poll
                with (patch("bot.series_live.subprocess.Popen",return_value=child) as started,
                      patch("bot.series_live.time.monotonic",lambda: clock[0]),
                      patch("bot.series_live.time.sleep",lambda dt: clock.__setitem__(0,clock[0]+dt))):
                    rc,forced=backend._run_child(root,"play.py",[],10.,JournalTail(root/"play.jsonl"))
                self.assertEqual(rc,0)
                self.assertEqual(forced,"f9" if halt else None)
                self.assertEqual(len(list((root/"frames").glob("*.jpg"))),1 if halt else 3)
                child.terminate.assert_not_called()
                child.kill.assert_not_called()
                self.assertIn(str((root/"stop").resolve()),started.call_args.args[0])

    def test_reload_and_play_are_distinct_exact_child_commands(self):
        from unittest.mock import Mock
        backend=self.make_backend()
        backend.stop_requested=lambda:False
        backend._pause_state=lambda:(True,False,None)
        backend.ensure_paused=lambda:True
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            def run(folder,script,args,timeout,tail=None):
                if script=="play.py":
                    (folder/"play.jsonl").write_text(
                        '\n'.join(json.dumps(row) for row in [
                            dict(event="start",t=0),
                            dict(event="route_end",t=3,done=True,place=9),
                            dict(event="series_end",t=4,end_t=3.1,paused=True,reason="session_end")])+'\n',
                        encoding="utf-8")
                    (folder/"play.status.json").write_text(
                        json.dumps(dict(version=1,journal_complete=True)),encoding="utf-8")
                return 0,None
            backend._run_child=Mock(side_effect=run)
            result=backend.run_attempt(root,("--alarm-hide",),8.)
            self.assertEqual(result.outcome,"route_done")
            self.assertEqual([x.args[1] for x in backend._run_child.call_args_list],["reload.py","play.py"])
            self.assertIn("--alarm-hide",backend._run_child.call_args_list[1].args[2])
            self.assertIn(str((root/"play.jsonl").resolve()),backend._run_child.call_args_list[1].args[2])

    def test_interruptible_reload_wait(self):
        from drive import Drive
        from unittest.mock import Mock,patch
        clock=[0.]
        drive=Drive.__new__(Drive)
        drive.window=Mock()
        drive.window.focused.return_value=True
        drive.cancelled=lambda:clock[0]>=.15
        with (patch("drive.time.monotonic",lambda:clock[0]),
              patch("drive.time.sleep",lambda dt:clock.__setitem__(0,clock[0]+dt))):
            with self.assertRaises(SystemExit):
                drive.wait(12.)
        self.assertLess(clock[0],.25)
