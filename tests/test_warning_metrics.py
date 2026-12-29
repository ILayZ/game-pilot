import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from det.warning_metrics import analyse_run, load_dataset, summarise, replay_run

BOX = [.1, .2, .3, .7]
OTHER = [.6, .2, .8, .7]


def encounter(key, kind, start=1., end=6., caught=6., visible=None):
    return dict(id=key, kind=kind, start=start, end=end, caught=caught,
                visible=[[start, end]] if visible is None else visible)


def fixture(encounters, samples, attempts=(), mode="control"):
    # sample: (frame, capture time, delivery time | None, labelled boxes | None,
    #          candidate list); candidate includes normal Recorder fields.
    events, frames, labels = [], [], []
    def event(t, frame, kind, **kw):
        events.append(dict(t=t, frame=frame, event=kind, **kw))
    event(0, 0, "capture")
    for frame, at, delivered, annotated, candidates in samples:
        frames.append(dict(t=at+.01, frame=frame, file=f"{frame:08}.jpg"))
        event(at+.01, frame, "capture", sampled=True, missed=0)
        event(at+.02, frame, "submit", source_time=at)
        if annotated is not None:
            labels.append(dict(frame=frame, boxes=[dict(encounter=k, box=b) for k,b in annotated]))
        if delivered is not None:
            event(delivered, frame+100, "result", source_frame=frame,
                  source_time=at, age=delivered-at, stale=delivered-at>=.6,
                  candidates=[dict(name=k, score=.9, box=b, rejected=r) for k,b,r in candidates])
    for frame, at, kind, ok in attempts:
        delivered = next(s[2] for s in samples if s[0] == frame)
        event(delivered+.001, frame+100, "threat", source_time=at, name=kind, started=True)
        event(delivered+.002, frame+100, "route", fleeing=True)
        event(delivered+.003, frame+100, "dispatch", ok=ok, down=["s"] if ok else [])
        event(delivered+.0025, frame+100, "key", key="s", pressed=True, control=mode=="control")
    event(10., 999, "route_end", details={"over": True})
    return (dict(version=1, t=10., reason="game_over", drops={}, frames=frames,
                 events=sorted(events, key=lambda x:x["t"])),
            dict(mode=mode, reviewed=[[0.,10.]], encounters=encounters, labels=labels))


class WarningTest(unittest.TestCase):
    def test_delivery_not_frame_time_and_late_dispatch(self):
        m, r = fixture([encounter("e", "chica")],
            [(1, 3.8, 4.15, [("e", BOX)], [("chica", BOX, None)])],
            [(1, 3.8, "chica", True)])
        row = analyse_run(m,r)["encounters"][0]
        self.assertAlmostEqual(row["detection"]["source"],3.8)
        self.assertAlmostEqual(row["detection"]["delivered"],4.15)
        self.assertAlmostEqual(row["reaction"],4.153)
        self.assertAlmostEqual(row["delivery_lead"],1.85)
        s = summarise([analyse_run(m,r)])["control"]["chica"]
        self.assertEqual(s["visible_caught"],1)
        self.assertEqual(s["delivery_ge_seconds"]["2"]["count"],0)
        self.assertEqual(s["delivery_ge_seconds"]["1"]["count"],1)

    def test_gap_is_one_encounter_and_missing_frame_not_negative(self):
        m,r = fixture([encounter("e","monty",visible=[[1,2.5],[3.5,6]])],
            [(1, 2., 2.2, [("e", BOX)], []),
             (2, 3., 3.2, [], []),
             (3, 4., 4.2, [("e", BOX)], [("monty", BOX,None)])])
        result=analyse_run(m,r)
        self.assertEqual(len(result["encounters"]),1)
        self.assertEqual(result["encounters"][0]["detection"]["source"],4.)
        self.assertEqual(summarise([result])["control"]["monty"]["encounters"],1)

    def test_invisible_not_a_miss_and_visible_no_result_is_miss(self):
        m,r=fixture([encounter("invisible","monty",visible=[])], [])
        m2,r2=fixture([encounter("e","chica")], [(1,2.,None,[("e",BOX)],[])])
        s=summarise([analyse_run(m,r),analyse_run(m2,r2)])["control"]
        self.assertEqual(s["monty"]["invisible_caught"],1)
        self.assertEqual(s["monty"]["missed"],0)
        self.assertEqual(s["chica"]["missed"],1)
        self.assertEqual(s["chica"]["delivery_ge_seconds"]["1"]["denominator"],1)

    def test_simultaneous_different_and_same_classes_one_to_one(self):
        es=[encounter("c","chica"),encounter("m","monty",caught=None),encounter("c2","chica",caught=None)]
        m,r=fixture(es,[(1, 2.,2.2,[("c",BOX),("c2",OTHER),("m",OTHER)],
                                  [("chica",BOX,None),("monty",OTHER,"lower_rank")])],
                    [(1,2.,"chica",True)])
        out={x["id"]:x for x in analyse_run(m,r)["encounters"]}
        self.assertIsNotNone(out["c"]["reaction"])
        self.assertIsNone(out["m"]["reaction"])
        self.assertIsNone(out["c2"]["detection"])
        self.assertIsNotNone(out["m"]["detection"])

    def test_stale_and_post_catch_dont_count_as_warning(self):
        m,r=fixture([encounter("e","chica")],
            [(1, 2.,3.,[("e",BOX)],[("chica",BOX,"stale")]),
             (2,5.8,6.1,[("e",BOX)],[("chica",BOX,None)])])
        row=analyse_run(m,r)["encounters"][0]
        self.assertEqual(row["detection"]["delivered"],3.)
        self.assertIsNone(row["usable_delivery"])
        self.assertIsNone(row["reaction"])

    def test_failed_dispatch_is_not_reaction(self):
        m,r=fixture([encounter("e","chica")],
            [(1,2.,2.2,[("e",BOX)],[("chica",BOX,None)])],
            [(1,2.,"chica",False)])
        row=analyse_run(m,r)["encounters"][0]
        self.assertIsNone(row["reaction"])
        self.assertIsNotNone(row["accepted"])

    def test_false_escape_rate_only_reviewed_exposure_and_unknown(self):
        m,r=fixture([encounter("e","monty",start=5.,end=6.)],
            [(1,2.,2.2,[],[("chica",BOX,None)]),
             (2,3.,3.2,None,[("chica",BOX,None)]),
             (3,5.2,5.4,[("e",BOX)],[("chica",BOX,None)])],
            [(1,2.,"chica",True),(2,3.,"chica",True),(3,5.2,"chica",True)])
        r["reviewed"]=[[0.,4.],[5.,7.]]
        s=summarise([analyse_run(m,r)])["control"]["chica"]
        self.assertEqual(s["false_retreats"],1)
        self.assertEqual(s["unattributed_retreats"],2)
        self.assertAlmostEqual(s["false_retreats_per_reviewed_minute_lower_bound"],10.)
        self.assertIsNone(s["false_retreats_per_reviewed_minute"])

    def test_unlabelled_result_unknown_and_dropped_events_refused(self):
        m,r=fixture([encounter("e","chica")],
            [(1,2.,2.2,None,[("chica",BOX,None)]),(2,3.,3.2,[("e",BOX)],[])])
        self.assertEqual(analyse_run(m,r)["encounters"][0]["status"],"unknown")
        m["drops"]={"events":1}
        with self.assertRaises(ValueError):
            analyse_run(m,r)

    def test_no_source_join_never_counts(self):
        m,r=fixture([encounter("e","chica")],
            [(1,2.,2.2,[("e",BOX)],[("chica",BOX,None)])])
        next(e for e in m["events"] if e["event"]=="result")["source_frame"]=99
        self.assertEqual(analyse_run(m,r)["encounters"][0]["status"],"unknown")

    def test_mode_separated(self):
        es=[encounter("e","chica")]
        samples=[(1,2.,2.2,[("e",BOX)],[("chica",BOX,None)])]
        result=[analyse_run(*fixture(es,samples,mode=mode)) for mode in ("control","observe")]
        self.assertEqual(set(summarise(result)),{"control","observe"})

    def test_offline_candidate_lead_not_claimed_as_live(self):
        m,r=fixture([encounter("e","chica")],
            [(1,3.8,4.0,[("e",BOX)],[("chica",BOX,None)])])
        result=replay_run(m,r,{1:({"candidates":[dict(name="chica",box=BOX,score=.9)],"seconds":.5})})
        row=result["encounters"][0]
        self.assertAlmostEqual(row["replay_compute_lead"],1.69)
        self.assertNotIn("reaction",row)
        self.assertNotIn("delivery_lead",row)

    def test_guard_track_proxy_requires_opt_in_and_matching_track(self):
        m,r=fixture([encounter("g","guard")],
            [(1,2.,2.2,[("g",BOX)],[("guard",BOX,"class")])])
        r["guard_avoid"]=True
        result=next(e for e in m["events"] if e["event"]=="result")
        result["candidates"][0]["track"]=7
        m["events"] += [dict(t=2.3,frame=103,event="guard_step",track=7,side="d"),
                        dict(t=2.31,frame=103,event="dispatch",ok=True,down=["d"])]
        m["events"].sort(key=lambda e:e["t"])
        row=analyse_run(m,r)["encounters"][0]
        self.assertEqual(row["reaction_kind"],"guard_step_track_proxy")
        self.assertEqual(row["reaction"],2.31)
        result["candidates"][0]["track"]=8
        self.assertIsNone(analyse_run(m,r)["encounters"][0]["reaction"])
        r["guard_avoid"]=False
        with self.assertRaises(ValueError):
            analyse_run(m,r)

    def test_invisible_encounter_at_source_cannot_establish_false_retreat(self):
        m,r=fixture([encounter("g","monty",start=1.,end=2.1,caught=None,visible=[])],
            [(1,2.,2.2,[],[("chica",BOX,None)])],[(1,2.,"chica",True)])
        out=analyse_run(m,r)["retreats"]["chica"]
        self.assertEqual(out.get("false_retreats",0),0)
        self.assertEqual(out["unattributed_retreats"],1)

    def test_unknown_actor_does_not_inflate_false_retreats(self):
        m,r=fixture([encounter("x","other")],
            [(1,2.,2.2,[("x",BOX)],[("chica",BOX,None)])],
            [(1,2.,"chica",True)])
        out=analyse_run(m,r)
        self.assertEqual(out["encounters"][0]["status"],"unsupported")
        self.assertEqual(out["retreats"]["chica"]["unattributed_retreats"],1)
        self.assertEqual(out["retreats"]["chica"].get("false_retreats",0),0)

    def test_recorded_threshold_below_live_detector_floor_refused(self):
        m,r=fixture([encounter("e","chica")],
                    [(1,2.,2.2,[("e",BOX)],[("chica",BOX,None)])])
        with self.assertRaisesRegex(ValueError,"recorded score"):
            analyse_run(m,r,score=.25)

    def test_high_audit_threshold_does_not_change_actual_reaction(self):
        m,r=fixture([encounter("e","chica")],
            [(1,2.,2.2,[("e",BOX)],[("chica",BOX,None)])],
            [(1,2.,"chica",True)])
        next(e for e in m["events"] if e["event"]=="result")["candidates"][0]["score"]=.55
        row=analyse_run(m,r,score=.65)["encounters"][0]
        self.assertIsNone(row["usable_delivery"])
        self.assertIsNotNone(row["reaction"])

    def test_exact_threshold_and_confirmed_dispatch_failure(self):
        m,r=fixture([encounter("e","chica")],
            [(1,3.8,4.,[("e",BOX)],[("chica",BOX,None)])],
            [(1,3.8,"chica",False)])
        s=summarise([analyse_run(m,r)])["control"]["chica"]
        self.assertEqual(s["delivery_ge_seconds"]["2"]["count"],1)
        self.assertEqual(s["reaction_ge_seconds"]["2"],dict(count=0,denominator=1,rate=0.))
        self.assertEqual(s["failed_starts"],1)
        self.assertEqual(s["unconfirmed_starts"],0)

    def test_overlapping_review_and_missing_box_refused(self):
        m,r=fixture([encounter("e","chica")],[(1,2.,2.2,[("e",BOX)],[])])
        bad=copy.deepcopy(r)
        bad["reviewed"]=[[0.,5.],[4.,10.]]
        with self.assertRaises(ValueError):
            analyse_run(m,bad)
        bad=copy.deepcopy(r)
        bad["labels"][0]["boxes"]=[]
        with self.assertRaises(ValueError):
            analyse_run(m,bad)

    def test_ambiguous_same_class_box_abstains(self):
        # The same result overlaps both different boxes equally.
        left=[.1,.2,.3,.7]
        right=[.3,.2,.5,.7]
        center=[.2,.2,.4,.7]
        # Increase overlap to .5 for both, preserving distinct target boxes.
        left=[.1,.2,.4,.7]
        right=[.2,.2,.5,.7]
        center=[.1,.2,.5,.7]
        m,r=fixture([encounter("a","chica"),encounter("b","chica",caught=None)],
            [(1,2.,2.2,[("a",left),("b",right)],[("chica",center,None)])])
        rows=analyse_run(m,r)["encounters"]
        self.assertEqual({row["status"] for row in rows},{"unknown"})

    def test_model_replay_uses_same_frames_and_reports_compute_only(self):
        import cv2
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import patch
        from det.compare import compare_warnings
        m,r=fixture([encounter("e","chica")],
            [(1,2.,2.2,[("e",BOX)],[("chica",BOX,None)]),
             (2,4.,4.2,[("e",BOX)],[])])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            raw=json.dumps(m).encode()
            (root/"manifest.json").write_bytes(raw)
            test=dict(id="SYNTH-1",recording_sha256="1"*64,split="test",
                      manifest="manifest.json",manifest_sha256=hashlib.sha256(raw).hexdigest(),
                      **r)
            path=root/"index.json"
            path.write_text(json.dumps(dict(version=1,runs=[test])),encoding="utf-8")
            for f in m["frames"]:
                self.assertTrue(cv2.imwrite(str(root/f["file"]),np.full((12,12,3),f["frame"]*50,np.uint8)))
            names=[root/"A.onnx",root/"B.onnx"]
            for i,name in enumerate(names):
                name.write_bytes(bytes([i])) # test double, not a model
            actual=[]
            class Detector:
                def __init__(self,path,_):
                    self.name=Path(path).name
                def look(self,image,score):
                    actual.append((self.name,int(image.mean()),score))
                    return [SimpleNamespace(name="chica",box=BOX,sure=.9)]
            with patch("bot.enemies.Detector",Detector):
                result=compare_warnings(path,names,.4)
                (root/"00000002.jpg").unlink()
                with self.assertRaises(ValueError):
                    compare_warnings(path,names,.4)
            self.assertEqual(actual[:6],[
                ("A.onnx",50,.25),("B.onnx",50,.25), # warmup
                ("A.onnx",50,.25),("B.onnx",50,.25),
                ("B.onnx",100,.25),("A.onnx",100,.25)])
            for model in result["offline_replay"]:
                self.assertEqual(model["inference"]["n"],2)
                self.assertEqual(model["summary"]["chica"]["matches"],1)
                self.assertNotIn("reaction",model["runs"][0]["encounters"][0])

    def test_recorder_v1_integration_no_model_or_game(self):
        from unittest.mock import patch
        import play
        from bot.recorder import Recorder
        from tests.benchmark_recorder import session_for
        from tests.encounters import enemy
        with tempfile.TemporaryDirectory() as d,patch.object(play,"time") as clock:
            clock.monotonic.return_value=100.
            rec=Recorder(d,clock=lambda:clock.monotonic.return_value)
            session=session_for(rec)
            e=enemy("chica",0,height=.35)[0]
            session.eyes.show=lambda image,t:setattr(session.eyes,"seen",(t,(e,)))
            try:
                self.assertTrue(session.step())
                clock.monotonic.return_value=100.25
                session.observer.over=lambda image:True
                self.assertFalse(session.step())
            finally:
                session.close()
                self.assertTrue(rec.close())
            path,=Path(d).glob("*/manifest.json")
            m=json.loads(path.read_text(encoding="utf-8"))
            review=dict(mode="observe",reviewed=[[100.,100.25]],
                        encounters=[encounter("e","chica",start=100.,end=100.25,caught=100.25)],
                        labels=[dict(frame=1,boxes=[dict(encounter="e",box=list(map(float,e.box)))])])
            result=analyse_run(m,review)
            row=result["encounters"][0]
            self.assertEqual(row["usable_delivery"],100.)
            self.assertEqual(row["reaction"],100.)
            self.assertEqual(row["reaction_source"]["source_frame"],1)

    def test_split_duplicate_and_cli_read_only(self):
        m,r=fixture([encounter("e","chica")],
            [(1,2.,2.2,[("e",BOX)],[("chica",BOX,None)])])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            raw=json.dumps(m).encode()
            (root/"manifest.json").write_bytes(raw)
            test=dict(id="SYNTH-1",recording_sha256="1"*64,split="test",
                      manifest="manifest.json",manifest_sha256=hashlib.sha256(raw).hexdigest(),
                      **r)
            other=dict(id="SYNTH-2",recording_sha256="2"*64,split="train")
            index=dict(version=1,runs=[test,other])
            path=root/"index.json"
            path.write_text(json.dumps(index),encoding="utf-8")
            self.assertEqual(len(load_dataset(path)),1)
            proc=subprocess.run([sys.executable,"det/compare.py","--warnings",str(path)],
                                capture_output=True,text=True,check=True)
            data=json.loads(proc.stdout)
            self.assertEqual(data["summary"]["control"]["chica"]["encounters"],1)
            other["recording_sha256"]="1"*64
            path.write_text(json.dumps(index),encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(path)

if __name__=="__main__":
    unittest.main()
