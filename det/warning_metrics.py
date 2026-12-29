"""GP-33: offline encounter audit. Only reads explicitly selected, reviewed windows."""
import hashlib
import json
import math
from pathlib import Path
import re
from collections import Counter

NAMES = ("chica", "monty", "guard")
ENCOUNTER_KINDS = NAMES + ("other", "unknown")
MOVEMENT = {"w", "a", "s", "d"}
SHA = re.compile(r"[0-9a-f]{64}")


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def timestamp(value):
    require(number(value) and value >= 0, "invalid timestamp")
    return value


def intervals(values, lower, upper):
    require(isinstance(values, list), "intervals must be a list")
    result = []
    for pair in values:
        require(isinstance(pair, list) and len(pair) == 2, "invalid interval")
        a, b = map(timestamp, pair)
        require(lower <= a < b <= upper and (not result or result[-1][1] <= a),
                "overlapping, unordered or out-of-range interval")
        result.append((a, b))
    return result


def within(at, spans):
    return any(a <= at < b for a, b in spans)


def covered(a, b, spans):
    # Adjacent review intervals are as good as one continuous interval.
    for left, right in spans:
        if left <= a < right:
            a = right
        if a >= b:
            return True
    return False


def box(value):
    require(isinstance(value, (tuple, list)) and len(value) == 4
            and all(number(v) and 0 <= v <= 1 for v in value)
            and value[0] < value[2] and value[1] < value[3], "invalid bounding box")
    return tuple(value)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.
    return w * h / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-w*h)


def matches(candidates, targets, score=.4):
    """Same score-ordered, class-aware, one-to-one IoU>=.4 as det/compare."""
    require(number(score) and .25 <= score <= 1, "invalid score threshold")
    left = list(enumerate(targets))
    matched, false, ambiguous = {}, [], set()
    for i, cand in sorted(enumerate(candidates), key=lambda x: -x[1]["score"]):
        if cand["score"] < score:
            continue
        options = [(iou(cand["box"], target["box"]), j) for j, target in left
                   if target["kind"] == cand["name"]]
        quality, j = max(options, default=(0., -1), key=lambda p:p[0])
        if quality >= .4:
            # Ties are ambiguous, not an arbitrary attribution to one enemy.
            ties = [j for q,j in options if abs(q-quality)<1e-12]
            if len(ties)>1:
                ambiguous.update(ties)
                continue
            matched[i] = j
            left = [(k,t) for k,t in left if k != j]
        else:
            false.append(i)
    return matched, false, ambiguous


def validate_candidates(candidates):
    require(isinstance(candidates, list), "invalid candidates")
    for c in candidates:
        require(isinstance(c, dict) and c.get("name") in NAMES and number(c.get("score"))
                and 0 <= c["score"] <= 1, "invalid candidate")
        box(c.get("box"))


def validate(manifest, review):
    require(isinstance(manifest, dict) and type(manifest.get("version")) is int and manifest["version"] == 1, "unsupported manifest")
    require(review.get("mode") in ("control", "observe"), "unknown input mode")
    require(review.get("guard_avoid") is None or type(review["guard_avoid"]) is bool,
            "invalid guard_avoid declaration")
    require(isinstance(manifest.get("events"), list) and manifest["events"], "missing events")
    events = manifest["events"]
    end = timestamp(manifest.get("t"))
    previous = -1
    for e in events:
        require(isinstance(e, dict) and isinstance(e.get("event"), str)
                and type(e.get("frame")) is int and e["frame"] >= 0, "invalid event")
        at = timestamp(e.get("t"))
        require(previous <= at <= end, "unordered or out-of-range event")
        previous = at
        if "control" in e:
            require(type(e["control"]) is bool and e["control"] == (review["mode"] == "control"),
                    "recorded input mode conflicts with annotation")
    drops = manifest.get("drops")
    require(isinstance(drops, dict) and all(type(n) is int and n >= 0 for n in drops.values()),
            "invalid drops")
    require(not drops.get("events"), "event loss: cannot score this window")
    reviewed = intervals(review.get("reviewed"), events[0]["t"], end)
    require(reviewed and reviewed[-1][1] <= events[-1]["t"], "review outside recorded events")
    seconds = sum(b-a for a,b in reviewed)

    frames = {}
    require(isinstance(manifest.get("frames"), list), "missing frames")
    previous = -1
    for f in manifest["frames"]:
        require(isinstance(f, dict) and type(f.get("frame")) is int and f["frame"] > 0
                and f["frame"] not in frames, "duplicate/invalid frame")
        at = timestamp(f.get("t"))
        require(previous <= at <= end and f.get("file") == f'{f["frame"]:08}.jpg',
                "invalid frame index")
        previous = at
        frames[f["frame"]] = f

    require(isinstance(review.get("encounters"), list), "missing encounters")
    encounters = {}
    catches = []
    for e in review["encounters"]:
        require(isinstance(e, dict) and isinstance(e.get("id"), str) and e["id"]
                and e["id"] not in encounters and e.get("kind") in ENCOUNTER_KINDS,
                "invalid encounter identity")
        a,b = timestamp(e.get("start")),timestamp(e.get("end"))
        require(a<b and covered(a,b,reviewed), "encounter is outside reviewed exposure")
        require("caught" in e, "missing explicit catch disposition")
        caught = e["caught"]
        # A catch terminates the independent encounter; exact offset depends on
        # review (observed game-over may be used, but must be stated by owner).
        if caught is not None:
            require(timestamp(caught)==b, "catch must be the encounter end")
            catches.append(caught)
        vis = intervals(e.get("visible"),a,b)
        encounters[e["id"]] = dict(e,visible=vis)
    require(len(catches) <= 1, "one independently attributed catch per recording window")

    labels = {}
    require(isinstance(review.get("labels"), list), "missing labels")
    for label in review["labels"]:
        require(isinstance(label,dict) and type(label.get("frame")) is int
                and label["frame"] in frames and label["frame"] not in labels
                and isinstance(label.get("boxes"), list), "invalid or duplicate frame labels")
        frame = label["frame"]
        at = frames[frame]["t"]
        require(within(at,reviewed), "frame label outside reviewed exposure")
        seen=set()
        targets=[]
        for target in label["boxes"]:
            key=target.get("encounter")
            require(key in encounters and key not in seen and within(at,encounters[key]["visible"]),
                    "box identity not independently visible at labelled frame")
            seen.add(key)
            targets.append(dict(id=key,kind=encounters[key]["kind"],box=box(target.get("box"))))
        # A fully labelled frame must contain every independently visible
        # encounter, and no identical ground truth boxes for same class.
        require(seen == {k for k,e in encounters.items() if within(at,e["visible"])},
                "incomplete frame labels")
        require(len({(t["kind"], t["box"]) for t in targets}) == len(targets),
                "ambiguous identical same-class boxes")
        labels[frame]=targets
    return events, reviewed, seconds, frames, encounters, labels


def valid_source(e, submissions, labels, frames):
    at = e.get("source_time")
    frame = e.get("source_frame")
    # Source time is the *start* of the capture (not the JPEG sample's time).
    # Verify a unique matching submit and a chronological delivered result.
    if not number(at) or at > e["t"] or type(frame) is not int:
        return False
    submitted = submissions.get(at, [])
    return (len(submitted)==1 and submitted[0]["frame"]==frame
            and at <= submitted[0]["t"] <= e["t"] and frame in labels
            and at <= frames[frame]["t"] <= e["t"])


def analyse_run(manifest, review, score=.4):
    events, reviewed, seconds, frames, encounters, labels = validate(manifest,review)
    require(number(score) and .4 <= score <= 1, "recorded score threshold must be >=.4")
    results, submissions = {}, {}
    observations = {k:dict(id=k,kind=e["kind"],caught=e["caught"],
                           visible_seconds=sum(b-a for a,b in e["visible"]),
                           labelled_frames=sum(any(t["id"]==k for t in ts) for ts in labels.values()),
                           detection=None, usable_delivery=None, usable_source=None, accepted=None,
                           reaction=None,reaction_source=None,
                           uncertain_results=0, uncertain_reactions=0,
                           reaction_applicable=e["kind"] in ("chica","monty") or
                           (e["kind"]=="guard" and review.get("guard_avoid") is True))
                    for k,e in encounters.items()}
    audits = {k:Counter() for k in NAMES}
    for e in events:
        if e["event"] == "submit":
            at=e.get("source_time")
            if number(at):
                submissions.setdefault(at,[]).append(e)
    for e in events:
        if e["event"] == "result":
            candidates=e.get("candidates")
            validate_candidates(candidates)
            at=e.get("source_time")
            if number(at):
                require(at not in results, "duplicate result source time")
            known=valid_source(e,submissions,labels,frames)
            target_by_candidate={}
            if known:
                targets=labels[e["source_frame"]]
                matched,_,ambiguous=matches(candidates,targets,score)
                for j in ambiguous:
                    k=targets[j]["id"]
                    if e["t"]<encounters[k]["end"]:
                        observations[k]["uncertain_results"]+=1
                # Actual dispatched action remains attributable even if the
                # audit changes score threshold. A hypothetical threshold
                # never changes historical input or movement.
                actual,_,_=matches(candidates,targets,.25)
                target_by_candidate={i:targets[j]["id"] for i,j in actual.items()}
                detection_keys={targets[j]["id"] for j in matched.values()}
                require(type(e.get("stale")) is bool and number(e.get("age"))
                        and e["age"]>=0 and abs(e["age"]-(e["t"]-at))<.1,
                        "invalid result freshness")
                # Recorder's result event lags the decision timestamp slightly;
                # use both recorded stale and pessimistic arrival age.
                fresh=not e["stale"] and e["t"]-at < .6
                for k in detection_keys:
                    obs=observations[k]
                    if e["t"]>=encounters[k]["end"]:
                        continue
                    if obs["detection"] is None:
                        obs["detection"]=dict(source=at,delivered=e["t"],source_frame=e["source_frame"])
                    if fresh and obs["usable_delivery"] is None:
                        obs["usable_delivery"]=e["t"]
                        obs["usable_source"]=dict(source=at,source_frame=e["source_frame"],delivered=e["t"])
            else:
                # Result source may be unsampled, stale or not independently labelled.
                # It is never a negative frame.
                for k,enc in encounters.items():
                    if enc["visible"] and enc["start"]<=e["t"]<enc["end"] and (
                            (number(at) and enc["start"]<=at<enc["end"]) or
                            not number(at)):
                        observations[k]["uncertain_results"]+=1
                fresh=False
            if number(at):
                results[at]=(e,known,fresh,target_by_candidate)
    seen_starts=set()
    for i,e in enumerate(events):
        if e["event"]!="threat" or e.get("started") is not True:
            continue
        kind=e.get("name")
        require(kind in NAMES, "unknown retreat class")
        at=e.get("source_time")
        key=(at,kind)
        require(number(at) and key not in seen_starts,"invalid or duplicate retreat start")
        seen_starts.add(key)
        if not within(e["t"],reviewed):
            audits[kind]["outside_review"]+=1
            continue
        record=results.get(at)
        matched=None
        known=False
        selected_valid=False
        if record:
            result,known,fresh,assignments=record
            selected=[j for j,c in enumerate(result["candidates"]) if c["name"]==kind
                      and "rejected" in c and c["rejected"] is None]
            if known and fresh and len(selected)==1 and result["frame"]==e["frame"] and result["t"]<=e["t"]:
                selected_valid=True
                k=assignments.get(selected[0])
                if k is not None and within(e["t"],[(encounters[k]["start"],encounters[k]["end"])]):
                    matched=k
        # Movement refers to dispatch on the decision tick, never to a later
        # unrelated command, and only if route still in escape mode.
        route=None
        dispatch=None
        for following in events[i+1:]:
            if (following["frame"]!=e["frame"] or
                    following["event"] in ("threat","route_end","interaction_failed")):
                break
            if following["event"]=="route":
                route=following
            if following["event"]=="dispatch":
                dispatch=following
                break
        moved=bool(route and route.get("fleeing") is True and dispatch
                   and dispatch.get("ok") is True and isinstance(dispatch.get("down"),list)
                   and MOVEMENT.intersection(dispatch["down"])
                   and within(dispatch["t"],reviewed))
        if matched is not None:
            obs=observations[matched]
            if obs["accepted"] is None:
                obs["accepted"]=e["t"]
            if moved and dispatch["t"] < encounters[matched]["end"] and obs["reaction"] is None:
                obs["reaction"]=dispatch["t"]
                obs["reaction_source"]=dict(source=at,source_frame=record[0]["source_frame"],delivered=record[0]["t"])
            elif not moved and (dispatch is None or dispatch.get("ok") is not False):
                obs["uncertain_reactions"]+=1
        if not moved:
            audits[kind]["failed_starts" if dispatch and dispatch.get("ok") is False else "unconfirmed_starts"]+=1
        elif matched is not None and dispatch["t"]<encounters[matched]["end"]:
            audits[kind]["true_retreats"]+=1
        elif (selected_valid and known and record and within(at,reviewed)
              and not labels[record[0]["source_frame"]] and not any(
                  enc["start"]<=moment<enc["end"] for enc in encounters.values()
                  for moment in (at,frames[record[0]["source_frame"]]["t"],dispatch["t"]))):
            # Empty, independently labelled source frame AND no encounter at
            # capture or dispatch. A real but invisible threat may already be
            # gone by dispatch; the false-retreat classification must abstain.
            audits[kind]["false_retreats"]+=1
        else:
            audits[kind]["unattributed_retreats"]+=1
            for k,enc in encounters.items():
                if kind==enc["kind"] and enc["start"]<=e["t"]<enc["end"]:
                    observations[k]["uncertain_reactions"]+=1
    for i,e in enumerate(events):
        if e["event"]!="guard_step" or not within(e["t"],reviewed):
            continue
        require(review.get("guard_avoid") is not False, "guard_step conflicts with disabled guard_avoid")
        audits["guard"]["guard_steps"]+=1
        track=e.get("track")
        side=e.get("side")
        linked=[]
        if type(track) is int and side in ("a","d"):
            for at,(result,known,fresh,assignments) in results.items():
                if known and fresh and result["t"]<=e["t"] and 0<=e["t"]-at<.65:
                    for j,k in assignments.items():
                        cand=result["candidates"][j]
                        if cand["name"]=="guard" and cand.get("track")==track:
                            linked.append((result["t"],k,at,result["source_frame"]))
        # Last attributable result is a track proxy, not a measured
        # exact guard decision source (older Recorder lacks that field).
        linked.sort(reverse=True)
        k=linked[0][1] if linked and len({key for _,key,_,_ in linked})==1 else None
        dispatch=None
        for following in events[i+1:]:
            if following["frame"]!=e["frame"] or following["event"] in ("guard_step","threat"):
                break
            if following["event"]=="dispatch":
                dispatch=following
                break
        if k is not None and encounters[k]["start"]<=e["t"]<encounters[k]["end"]:
            obs=observations[k]
            if (dispatch and dispatch.get("ok") is True
                    and isinstance(dispatch.get("down"),list) and side in dispatch["down"]
                    and dispatch["t"]<encounters[k]["end"] and within(dispatch["t"],reviewed)):
                if obs["reaction"] is None:
                    obs["reaction"]=dispatch["t"]
                    obs["reaction_source"]=dict(source=linked[0][2],source_frame=linked[0][3],delivered=linked[0][0])
                if obs["accepted"] is None:
                    obs["accepted"]=e["t"]
                audits["guard"]["linked_guard_steps"]+=1
                continue
        audits["guard"]["unattributed_guard_steps"]+=1
        for key,enc in encounters.items():
            if enc["kind"]=="guard" and enc["start"]<=e["t"]<enc["end"]:
                observations[key]["uncertain_reactions"]+=1
    for k,obs in observations.items():
        caught=obs["caught"]
        if obs["kind"] not in NAMES:
            obs["status"]="unsupported"
        elif not obs["visible_seconds"]:
            obs["status"]="invisible"
        elif not obs["labelled_frames"] or obs["uncertain_results"]:
            obs["status"]="unknown"
        elif obs["usable_delivery"] is None:
            obs["status"]="missed"
        else:
            obs["status"]="detected"
        obs["reaction_kind"]="guard_step_track_proxy" if obs["kind"]=="guard" else "visual_flee_dispatch"
        obs["delivery_lead"]=None if caught is None or obs["usable_delivery"] is None else caught-obs["usable_delivery"]
        obs["reaction_lead"]=None if caught is None or obs["reaction"] is None else caught-obs["reaction"]
    return dict(mode=review["mode"], reviewed_seconds=seconds, encounters=list(observations.values()),
                retreats={k:dict(c) for k,c in audits.items()})


def rates(rows,key):
    result={}
    for n in (1,2,3):
        hit=sum(r[key] is not None and r[key]>=n-1e-9 for r in rows)
        result[str(n)]=dict(count=hit,denominator=len(rows),rate=hit/len(rows) if rows else None)
    return result


def summarise(runs):
    out={}
    for mode in ("control","observe"):
        selected=[r for r in runs if r["mode"]==mode]
        if not selected:
            continue
        seconds=sum(r["reviewed_seconds"] for r in selected)
        classes={}
        for kind in ENCOUNTER_KINDS+("all_supported",):
            kinds=NAMES if kind=="all_supported" else (kind,)
            rows=[e for r in selected for e in r["encounters"] if e["kind"] in kinds]
            caught=[e for e in rows if e["caught"] is not None]
            visible=[e for e in caught if e["visible_seconds"]>0]
            scorable=[e for e in visible if e["status"] not in ("unknown","unsupported")]
            reaction_scorable=[e for e in scorable if e["reaction_applicable"] and not e["uncertain_reactions"]]
            audits=Counter()
            for r in selected:
                for k in kinds:
                    audits.update(r["retreats"].get(k,{}))
            false=audits["false_retreats"]
            unknown=audits["unattributed_retreats"]+audits["unconfirmed_starts"]
            classes[kind]=dict(recordings=len(selected),encounters=len(rows),caught=len(caught),
                visible_encounters=sum(e["visible_seconds"]>0 for e in rows),
                unknown_encounters=sum(e["status"]=="unknown" for e in rows),
                unsupported_encounters=sum(e["status"]=="unsupported" for e in rows),
                raw_detected=sum(e["detection"] is not None for e in rows),
                visible_caught=len(visible),
                invisible_caught=len(caught)-len(visible),unknown_visible_caught=len(visible)-len(scorable),
                unknown_reaction_visible_caught=len(visible)-len(reaction_scorable),
                missed=sum(e["status"]=="missed" for e in rows),
                detected=sum(e["status"]=="detected" for e in rows),
                delivery_ge_seconds=rates(scorable,"delivery_lead"),
                reaction_ge_seconds=rates(reaction_scorable,"reaction_lead"),
                # Known hits divided by all caught are conservative lower bounds.
                delivery_ge_seconds_all_caught_lower_bound=rates([e for e in caught if e["kind"] in NAMES],"delivery_lead"),
                reaction_ge_seconds_all_caught_lower_bound=rates([e for e in caught if e["reaction_applicable"]],"reaction_lead"),
                reviewed_seconds=seconds,false_retreats=false,
                unattributed_retreats=audits["unattributed_retreats"],
                unconfirmed_starts=audits["unconfirmed_starts"],failed_starts=audits["failed_starts"],
                outside_review=audits["outside_review"], guard_steps=audits["guard_steps"],
                linked_guard_steps=audits["linked_guard_steps"],unattributed_guard_steps=audits["unattributed_guard_steps"],
                true_retreats=audits["true_retreats"],
                false_retreats_per_reviewed_minute_lower_bound=60*false/seconds if seconds and kind not in ("other","unknown") else None,
                false_retreats_per_reviewed_minute=60*false/seconds if seconds and not unknown and kind not in ("other","unknown") else None)
        out[mode]=classes
    return out


def load_dataset(path):
    path=Path(path)
    dataset=json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(dataset,dict) and type(dataset.get("version")) is int and dataset["version"]==1 and isinstance(dataset.get("runs"),list),
            "unsupported split index")
    seen=set()
    digests=set()
    manifests=set()
    runs=[]
    for run in dataset["runs"]:
        require(isinstance(run,dict) and isinstance(run.get("id"),str) and run["id"]
                and run["id"] not in seen and run.get("split") in ("train","val","test")
                and isinstance(run.get("recording_sha256"),str) and SHA.fullmatch(run["recording_sha256"])
                and run["recording_sha256"] not in digests,"invalid or duplicate/split-crossing recording")
        seen.add(run["id"])
        digests.add(run["recording_sha256"])
        if run["split"]!="test":
            continue
        require(isinstance(run.get("manifest"),str) and isinstance(run.get("manifest_sha256"),str)
                and SHA.fullmatch(run["manifest_sha256"]) and run["manifest_sha256"] not in manifests,
                "missing or duplicate manifest digest")
        p=path.parent / run["manifest"]
        require(p.name=="manifest.json" and not p.parent.name.endswith(".partial"),"not a completed manifest")
        raw=p.read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        require(digest==run["manifest_sha256"],"manifest digest mismatch")
        manifests.add(digest)
        m=json.loads(raw)
        validate(m,run)
        runs.append((run["id"],p,m,run))
    require(runs,"no test recordings")
    return runs


def replay_run(manifest,review,observations,score=.4):
    """Offline compute-only scenario. No substitute for delivery or dispatch."""
    _,_,_,frames,encounters,labels=validate(manifest,review)
    require(set(observations)==set(labels),"replay must use exactly the independently labelled frames")
    rows={k:dict(id=k,kind=e["kind"],caught=e["caught"],visible_seconds=sum(b-a for a,b in e["visible"]),
                 source_lead=None,replay_compute_lead=None,matched_frames=0,labelled_frames=0,ambiguous_frames=0)
          for k,e in encounters.items()}
    fp=Counter()
    ambiguity=0
    elapsed=[]
    for frame,targets in labels.items():
        result=observations[frame]
        sec=result.get("seconds")
        require(number(sec) and sec>=0,"invalid replay compute time")
        candidates=result.get("candidates")
        validate_candidates(candidates)
        for t in targets:
            rows[t["id"]]["labelled_frames"]+=1
        matched,false,ambiguous=matches(candidates,targets,score)
        ambiguity+=len(ambiguous)
        for j in ambiguous:
            rows[targets[j]["id"]]["ambiguous_frames"]+=1
        elapsed.append(sec*1000)
        for i in false:
            fp[candidates[i]["name"]]+=1
        for j in matched.values():
            k=targets[j]["id"]
            r=rows[k]
            r["matched_frames"]+=1
            if r["caught"] is not None:
                lead=r["caught"]-frames[frame]["t"]
                compute=lead-sec
                r["source_lead"]=lead if r["source_lead"] is None else max(r["source_lead"],lead)
                r["replay_compute_lead"]=compute if r["replay_compute_lead"] is None else max(r["replay_compute_lead"],compute)
    return dict(encounters=list(rows.values()),false_positive_boxes=dict(fp),labelled_frames=len(labels),
                ambiguous_boxes=ambiguity,inference_ms=elapsed)


def replay_summary(runs):
    rows=[row for run in runs for row in run["encounters"]]
    result={}
    for kind in NAMES:
        es=[r for r in rows if r["kind"]==kind]
        labelled=[r for r in es if r["caught"] is not None and r["labelled_frames"]]
        caught=[r for r in labelled if not r["ambiguous_frames"]]
        result[kind]=dict(encounters=len(es),caught_labelled=len(labelled),caught_scorable=len(caught),matches=sum(r["matched_frames"]>0 for r in es),
                          source_ge_seconds=rates(caught,"source_lead"),
                          compute_ge_seconds=rates(caught,"replay_compute_lead"),
                          false_positive_boxes=sum(r["false_positive_boxes"].get(kind,0) for r in runs))
    return result
