"""Resumable FNAF A/B attempt series. All output remains under runs/."""
import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import shlex
import statistics
import sys
import time

import cv2
import numpy as np

from bot.series_provenance import SCHEMA, capture, digest

ROOT = Path(__file__).resolve().parent
VALID = {"mission_completed", "interaction_failed", "hide_failed", "unresolved", "caught", "route_lost", "route_done", "time_limit", "stuck"}
NOT_FOUND = "место на маршруте не найдено"      # play.py: дорогу не нашли ни разу, route_end при этом нет
START_ROOM = 30        # узлов: дальше бот из стартовой комнаты точно вышел
DISRUPTED = {"focus_lost", "f9", "reload_failed", "program_failed", "pause_failed", "interrupted"}
BOOL_FLAGS = {"--alarm-hide", "--smooth", "--no-smooth", "--shelter-cameras", "--audio-alert",
              "--audio-cue", "--guard-avoid", "--record-failures", "--profile-loop"}
VALUE_FLAGS = {"--eyes-hz", "--guard-timeout", "--cv-threads"}


def arm_flags(text):
    args = shlex.split(text)
    seen, i = set(), 0
    while i < len(args):
        flag = args[i]
        if flag in seen or flag not in BOOL_FLAGS | VALUE_FLAGS:
            raise ValueError(f"Недопустимый/повторный параметр варианта: {flag}")
        seen.add(flag)
        if {"--smooth", "--no-smooth"} <= seen:
            raise ValueError("--smooth и --no-smooth вместе")
        i += 1
        if flag in VALUE_FLAGS:
            if i >= len(args):
                raise ValueError(f"Нет значения: {flag}")
            value = args[i]
            try:
                number = float(value)
                if (not math.isfinite(number) or
                        flag == "--eyes-hz" and (number not in (5,10,15) or str(int(number)) != value) or
                        flag == "--cv-threads" and (not 1 <= number <= 32 or str(int(number)) != value) or
                        flag == "--guard-timeout" and not 0 < number <= 1):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"Недопустимое значение {flag}: {value}") from exc
            i += 1
    return tuple(args)


@dataclass(frozen=True)
class Config:
    a: tuple
    b: tuple
    pairs: int
    minutes: float
    route: str = "routes/west_arcade"

    def __post_init__(self):
        if type(self.pairs) is not int or self.pairs < 1:
            raise ValueError("pairs должен быть положительным целым")
        if not math.isfinite(self.minutes) or self.minutes <= 0:
            raise ValueError("minutes должен быть положительным конечным числом")
        for arm in (self.a,self.b):
            if arm_flags(shlex.join(arm)) != arm:
                raise ValueError("некорректные флаги")

    def as_json(self):
        return dict(version=1, a=list(self.a), b=list(self.b), pairs=self.pairs,
                    minutes=self.minutes, route=self.route)

    @property
    def order(self):
        return [arm for i in range(self.pairs) for arm in ("AB" if i % 2 == 0 else "BA")]


@dataclass(frozen=True)
class AttemptResult:
    outcome: str
    seconds: float | None = None
    furthest_node: float | None = None
    breakers: int | None = None
    paused: bool = False
    reason: str | None = None
    breaker_ids: tuple | list | None = None
    last_place: float | None = None
    last_confirmed_node: int | None = None
    mission_completed: bool | None = None
    seen_node: float | None = None       # самый дальний узел, где место узнано по картинке, а не по счёту шагов

    def __post_init__(self):
        if self.outcome not in VALID | DISRUPTED:
            raise ValueError("unknown attempt outcome")
        if self.outcome in VALID and not self.paused:
            raise ValueError("unverified pause cannot be a valid attempt")


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w",encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        import os
        os.fsync(file.fileno())
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def locked(root):
    """OS lock, automatically released on abrupt exit; no PID guessing."""
    with (root/"series.lock").open("a+b") as lock:
        lock.seek(0,2)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if __import__("os").name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Эта папка серии уже используется") from exc
        yield


def _manifest(config, provenance):
    if not isinstance(provenance, dict) or provenance.get("schema") != SCHEMA:
        raise ValueError("manifest: unsupported fingerprint schema")
    required = {"schema", "code", "route", "model", "templates", "settings", "runtime"}
    if not required <= provenance.keys():
        raise ValueError("manifest: incomplete fingerprint")
    data = dict(config.as_json(), version=SCHEMA, provenance=provenance)
    return dict(data, fingerprint=digest(data))


def _validate_manifest(data):
    if not isinstance(data, dict) or data.get("version") != SCHEMA:
        raise ValueError("legacy manifest: версия не подтверждает входные данные; сохраните папку, начните новую серию")
    try:
        config = Config(tuple(data["a"]), tuple(data["b"]), data["pairs"],
                        data["minutes"], data["route"])
        expected = _manifest(config, data["provenance"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("manifest: invalid schema") from exc
    if data != expected:
        raise ValueError("manifest: fingerprint mismatch")
    return config


def _check_manifest(stored, current):
    _validate_manifest(stored)
    if stored == current:
        return
    changes = [k for k in sorted(stored["provenance"].keys() | current["provenance"].keys())
               if stored["provenance"].get(k) != current["provenance"].get(k)]
    if not changes:
        changes = ["series settings"]
    raise ValueError("Несовместимое возобновление (manifest): изменено " + ", ".join(changes))


def _receipt(folder, config, fingerprint):
    row=read_json(folder/"attempt.json")
    if (not isinstance(row, dict) or row.get("version")!=SCHEMA
            or row.get("fingerprint")!=fingerprint
            or type(row.get("slot")) is not int
            or not 0 <= row["slot"] < len(config.order)
            or row.get("arm") != config.order[row["slot"]]
            or type(row.get("sequence")) is not int or row["sequence"] < 1
            or folder.name != f'{row["sequence"]:06d}'):
        raise ValueError(f"attempt receipt: некорректная попытка {folder.name}")
    return row


def _result_json(result, row):
    data = dict(asdict(result), receipt=row)
    return dict(data, result_sha256=digest(data))


def _read_result(folder, row):
    data = read_json(folder/"result.json")
    if not isinstance(data, dict) or data.get("receipt") != row:
        raise ValueError("result receipt: результат не принадлежит попытке")
    payload = {k:v for k,v in data.items() if k != "result_sha256"}
    if data.get("result_sha256") != digest(payload):
        raise ValueError("result receipt: fingerprint mismatch")
    result = AttemptResult(**{k:v for k,v in payload.items() if k != "receipt"})
    if _ambiguous_completion(result):
        raise ValueError("result receipt: contradictory mission completion")
    return result


def _ambiguous_completion(result):
    flag = result.mission_completed
    return ((flag is not None and type(flag) is not bool)
            or (result.outcome == "mission_completed" and flag is not True)
            or (result.outcome != "mission_completed" and flag is True))


def _finish(folder, result, root, row):
    target=root/("valid" if result.outcome in VALID else "disrupted")/folder.name
    if target.exists():
        raise ValueError("Повтор результата попытки")
    atomic_json(folder/"result.json",_result_json(result, row))
    folder.rename(target)


def _records(root, config, fingerprint):
    rows=[]
    for category in ("valid","disrupted"):
        for folder in sorted((root/category).iterdir()):
            row=_receipt(folder, config, fingerprint)
            result=_read_result(folder, row)
            if (category=="valid") != (result.outcome in VALID):
                raise ValueError("Попытка в неверной категории")
            rows.append((row,result))
    rows.sort(key=lambda item:item[0]["sequence"])
    if [r["sequence"] for r,_ in rows] != list(range(1,len(rows)+1)):
        raise ValueError("Пропуск или повтор порядкового номера")
    slot=0
    for row,result in rows:
        if row["slot"] != slot:
            raise ValueError("Нарушена последовательность A/B")
        if result.outcome in VALID:
            slot+=1
    return rows,slot


BREAKER_IDS = {"breaker_1", "breaker_2", "breaker_3"}


def _reported_breaker_count(result):
    count = result.breakers
    return count if type(count) is int and 0 <= count <= len(BREAKER_IDS) else None


def _confirmed_breaker_ids(result):
    count,ids = _reported_breaker_count(result),result.breaker_ids
    if (count is not None and isinstance(ids,(tuple,list))
            and all(isinstance(x,str) and x in BREAKER_IDS for x in ids)
            and len(ids) == len(set(ids)) == count):
        return sorted(ids)
    return None


def _breaker_snapshots(mission):
    """Validate each raw cumulative snapshot before any normalization.

    Repeated identical (or increasing) snapshots from one attempt are normal.
    Invalid/partial evidence never becomes a valid set by union, filtering or
    truncation. A reported integer count is kept separately from corroborated
    IDs; any inconsistent count history makes even that count unknown.
    """
    count=ids=None
    bad_count=bad_ids=False
    for row in mission:
        raw_count,raw_ids=row.get("breakers"),row.get("ids")
        valid_count=type(raw_count) is int and 0 <= raw_count <= len(BREAKER_IDS)
        if not valid_count or (count is not None and raw_count<count):
            bad_count=True
        if valid_count:
            count=raw_count
        valid_ids=(valid_count and isinstance(raw_ids,list)
                   and all(isinstance(x,str) and x in BREAKER_IDS for x in raw_ids)
                   and len(raw_ids)==len(set(raw_ids))==raw_count)
        if not valid_ids:
            bad_ids=True
        else:
            current=set(raw_ids)  # safe only after validating the raw list
            if ids is not None and not ids <= current:
                bad_ids=True
            ids=current
    return (None if bad_count else count,
            None if bad_count or bad_ids or ids is None else sorted(ids))


def paired_report(records, config):
    """Only compatible, valid attempts consume slots. Unknown is never zero."""
    valid = {row["slot"]: result for row, result in records if result.outcome in VALID}
    technical = Counter(r.outcome for _,r in records if r.outcome in DISRUPTED)
    pairs, mission, progress, outcomes = [], Counter(), Counter(), Counter()
    orders = {order: {"planned": 0, "complete": 0, "incomplete": 0} for order in ("AB","BA")}
    lower = upper = 0

    def side(result):
        if result is None:
            return None
        node = result.last_confirmed_node
        return dict(outcome=result.outcome, mission_completed=result.mission_completed,
                    last_confirmed_node=node if type(node) is int and node >= 0 else None,
                    reported_breaker_count=_reported_breaker_count(result),
                    confirmed_breaker_ids=_confirmed_breaker_ids(result))

    breaker_progress=Counter()
    for i in range(config.pairs):
        slots = (2*i, 2*i+1)
        order = "".join(config.order[j] for j in slots)
        ab = {arm: side(valid.get(slot)) for arm,slot in zip(order,slots)}
        a,b = ab["A"],ab["B"]
        complete = a is not None and b is not None
        pair = dict(pair=i+1, order=order, complete=complete, **ab,
                    technical_attempts=[dict(arm=row["arm"], outcome=result.outcome, reason=result.reason)
                                        for row,result in records
                                        if row["slot"] in slots and result.outcome in DISRUPTED])
        pairs.append(pair)
        orders[order]["planned"] += 1
        orders[order]["complete" if complete else "incomplete"] += 1
        if not complete:
            continue
        outcomes[(a["outcome"],b["outcome"])] += 1
        x,y = a["mission_completed"],b["mission_completed"]
        label = ("unknown" if x is None or y is None else "both" if x and y else
                 "A_only" if x else "B_only" if y else "neither")
        mission[label] += 1
        # Sharp descriptive missingness bounds, not a sampling confidence interval.
        lower += (0 if y is None else int(y)) - (1 if x is None else int(x))
        upper += (1 if y is None else int(y)) - (0 if x is None else int(x))
        n,m = a["last_confirmed_node"],b["last_confirmed_node"]
        progress["unknown" if n is None or m is None else "A_higher" if n>m
                 else "B_higher" if m>n else "tie"] += 1
        pair["B_minus_A_confirmed_node"] = None if n is None or m is None else m-n
        ids_a,ids_b=a["confirmed_breaker_ids"],b["confirmed_breaker_ids"]
        delta=None if ids_a is None or ids_b is None else len(ids_b)-len(ids_a)
        pair["B_minus_A_confirmed_breakers"]=delta
        breaker_progress["unknown" if delta is None else "A_higher" if delta<0
                         else "B_higher" if delta>0 else "tie"] += 1
    count = sum(x["complete"] for x in pairs)
    return dict(planned_pairs=config.pairs, complete_pairs=count,
                incomplete_pairs=config.pairs-count, by_order=orders, pairs=pairs,
                technical_attempts=sum(technical.values()), technical_outcomes=dict(sorted(technical.items())),
                mission=dict({k:mission[k] for k in ("both","A_only","B_only","neither","unknown")},
                             B_minus_A_bounds=[lower/count,upper/count] if count else None),
                progress={k:progress[k] for k in ("A_higher","B_higher","tie","unknown")},
                breaker_progress={k:breaker_progress[k] for k in ("A_higher","B_higher","tie","unknown")},
                outcomes=[dict(A=a,B=b,n=n) for (a,b),n in sorted(outcomes.items())],
                interpretation="Описательные пары, не независимые выборки; границы учитывают неизвестные исходы, не являются ДИ. Победитель не объявляется.")


def read_report(root):
    """Rebuild from private receipts; no backend, no writes, no current input reads."""
    root = Path(root)
    manifest = read_json(root/"series.json")
    config = _validate_manifest(manifest)
    records, slot = _records(root, config, manifest["fingerprint"])
    return dict(fingerprint=manifest["fingerprint"], completed_slots=slot,
                total_slots=len(config.order), paired=paired_report(records,config),
                pending=len([p for p in (root/"pending").iterdir()
                             if not p.name.endswith(".preparing")]),
                summary=summarize([(row["arm"],r) for row,r in records]))


def summarize(rows):
    report={}
    for arm in ("A","B"):
        samples=[r for a,r in rows if a==arm and r.outcome in VALID]
        def median(name):
            known=[getattr(r,name) for r in samples if getattr(r,name) is not None]
            return statistics.median(known) if known else None
        counts=[_reported_breaker_count(r) for r in samples]
        known_counts=[count for count in counts if count is not None]
        ids=[_confirmed_breaker_ids(r) for r in samples]
        report[arm]=dict(n=len(samples),outcomes=dict(sorted(Counter(r.outcome for r in samples).items())),
                         median_confirmed_node=median("last_confirmed_node"),
                         median_seconds=median("seconds"),median_furthest_node=median("furthest_node"),
                         median_breakers=statistics.median(known_counts) if known_counts else None,
                         breaker_counts=counts,breaker_ids_unknown=sum(value is None for value in ids),
                         breaker_ids=dict(Counter(b for value in ids if value is not None for b in value)))
    report["interpretation"]="Медианы описательны; вывод только из подтверждённых пар, победитель не объявляется."
    return report


def _start_losses(records):
    """Сколько последних попыток подряд бот потерялся или застрял, не выйдя из стартовой комнаты. Срывы не в счёт."""
    count = 0
    for _, r in reversed(records):
        if r.outcome not in VALID:
            continue
        if r.outcome not in ("route_lost", "stuck") or (r.seen_node or 0) >= START_ROOM:
            break
        count += 1
    return count


def run(root, config, backend, *, fingerprint=None, between_stop=lambda:False, time_over=lambda:False,
        reset_retries=False):
    """Resume exact slot order and identical inputs; only valid outcomes consume a slot."""
    fingerprint = fingerprint or (lambda: capture(ROOT,config))
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    with locked(root):
        manifest=root/"series.json"
        if manifest.exists():
            stored=read_json(manifest)
            _validate_manifest(stored)  # legacy fails before reading private inputs
            current=_manifest(config,fingerprint())
            _check_manifest(stored,current)
        else:
            # Never silently adopt old attempts after a deleted manifest.
            unexpected = [p for p in root.iterdir()
                          if p.name not in ("series.lock","series.json.tmp")
                          and not (p.is_file() and p.name.startswith("abandoned-manifest.")
                                   and p.name.endswith(".tmp"))]
            if unexpected:
                raise ValueError("manifest отсутствует; существующие данные не изменены")
            stored=_manifest(config,fingerprint())
            tmp=manifest.with_suffix(".json.tmp")
            if tmp.exists():
                tmp.rename(root/("abandoned-manifest."+str(time.time_ns())+".tmp"))
            atomic_json(manifest,stored)
        token=stored["fingerprint"]
        for part in ("pending","valid","disrupted"):
            (root/part).mkdir(exist_ok=True)
        records,slot=_records(root,config,token)
        pending=[]
        preparing=[]
        for folder in sorted((root/"pending").iterdir()):
            if folder.name.startswith(".") and folder.name.endswith(".preparing"):
                preparing.append(folder)
            else:
                pending.append((folder,_receipt(folder,config,token)))
        if len(pending)>1:
            raise ValueError("attempt receipt: ambiguous pending attempts")
        # Validate before recovering or moving anything.
        recovered_pause=True
        for folder,row in pending:
            if row["slot"]!=slot or row["sequence"]!=len(records)+1:
                raise ValueError("attempt receipt: unexpected pending slot")
            saved=(folder/"result.json").exists()
            if saved:
                result=_read_result(folder,row)
            if not backend.recover_pending(folder):
                raise RuntimeError("Предыдущий процесс ещё работает; новая попытка не начата")
            recovered_pause=backend.ensure_paused()
            if not saved:
                result=AttemptResult("interrupted",reason="runner_interrupted",paused=recovered_pause)
            _finish(folder,result,root,row)
        for folder in preparing:
            abandoned=root/"abandoned-preparations"
            abandoned.mkdir(exist_ok=True)
            folder.rename(abandoned/(folder.name+"."+str(time.time_ns())))
        records,slot=_records(root,config,token)
        streak=0
        if not reset_retries:
            for _,r in reversed(records):
                if r.outcome in VALID or r.outcome=="f9":
                    break
                streak+=1
        checked=len(records) if reset_retries else 0      # после ручной проверки прежние потери на старте не считаем
        reason="complete" if recovered_pause else "pause_unverified"
        while recovered_pause and slot < len(config.order):
            if backend.stop_requested():
                reason="f9"
                break
            if between_stop():
                reason="stop_file"
                break
            if time_over():
                reason="until"
                break
            if streak>=3:
                reason="three_disruptions"
                break
            if _start_losses(records[checked:])>=3:          # 02.01.2027 так пропали 58 попыток подряд: дело в машине или сейве, не в боте
                reason="lost_at_start"
                break
            try:
                _check_manifest(stored,_manifest(config,fingerprint()))
            except (ValueError,OSError):
                # Previously finished slots remain reportable if inputs change
                # between attempts. The next slot never launches.
                reason="provenance_changed"
                break
            arm=config.order[slot]
            sequence=len(records)+1
            folder=root/"pending"/f"{sequence:06d}"
            preparing=folder.with_name("."+folder.name+".preparing")
            preparing.mkdir()
            row=dict(version=SCHEMA,sequence=sequence,slot=slot,arm=arm,fingerprint=token)
            atomic_json(preparing/"attempt.json",row)
            preparing.rename(folder)
            try:
                if hasattr(backend,"prepare_attempt"):
                    backend.prepare_attempt(folder,stored["provenance"])
                _check_manifest(stored,_manifest(config,fingerprint()))
                result=backend.run_attempt(folder,config.a if arm=="A" else config.b,config.minutes)
            except Exception:
                # The live backend owns process cleanup even on exceptions.
                result=AttemptResult("program_failed",reason="attempt_exception")
            if not result.paused:
                confirmed=backend.ensure_paused()
                if not confirmed:
                    result=replace(result,outcome="pause_failed",reason=result.outcome,paused=False)
                else:
                    result=replace(result,paused=True)
            changed=False
            try:
                _check_manifest(stored,_manifest(config,fingerprint()))
            except (ValueError,OSError):
                changed=True
                atomic_json(folder/"unverified-result.json",asdict(result))
                result=AttemptResult("program_failed",reason="provenance_changed",paused=result.paused)
            if _ambiguous_completion(result):
                atomic_json(folder/"unverified-result.json",asdict(result))
                if result.outcome in DISRUPTED:
                    # Preserve the actual technical stop, never promote it.
                    result=replace(result,mission_completed=None)
                else:
                    result=AttemptResult("program_failed",reason="ambiguous_completion",paused=result.paused)
            _finish(folder,result,root,row)
            records.append((row,result))
            if result.outcome in VALID:
                slot+=1
                streak=0
            else:
                streak+=1
            print(f"Попытка {sequence}, {arm}: {result.outcome}",flush=True)
            if changed:
                reason="provenance_changed"
                break
            if result.outcome=="f9" or backend.stop_requested():
                reason="f9"
                break
            if not result.paused:
                reason="pause_unverified"
                break
        paused=backend.ensure_paused()
        if not paused and reason not in ("pause_unverified", "provenance_changed"):
            reason="pause_unverified"
        result=dict(reason=reason,paused=paused,completed_slots=slot,total_slots=len(config.order),
                    fingerprint=token,disruptions=sum(r.outcome not in VALID for _,r in records),
                    paired=paired_report(records,config),
                    summary=summarize([(row["arm"],r) for row,r in records]))
        atomic_json(root/"summary.json",result)
        return result


class Stuck:
    """Continuous near-identical, non-exempt picture for 90 s."""
    def __init__(self):
        self.at=self.since=self.anchor=None

    def observe(self,at,image,exempt):
        previous=self.at
        self.at=at
        if exempt or previous is not None and at-previous>2.5:
            self.since=self.anchor=None
        if exempt:
            return False
        frame=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(64,40)).astype(np.float32)
        frame=(frame-frame.mean())/(frame.std()+1)
        if self.anchor is None or np.abs(frame-self.anchor).mean()>=.14:
            self.anchor,self.since=frame,at
        return at-self.since>=90


class JournalState:
    def __init__(self):
        self.hidden=self.waiting=self.taught=False
        self.last_at=None

    @property
    def exempt(self):
        return self.hidden or self.waiting or self.taught

    def feed(self,row):
        event=row.get("event")
        self.last_at=row.get("t",self.last_at)
        if event in ("hide_start","hide_entered"):
            self.hidden=True
        elif event in ("hide_left","hide_failed"):
            self.hidden=False
        elif event=="wait_start":
            self.waiting=True
        elif event=="wait_end":
            self.waiting=False
        elif event=="follow":
            self.taught=bool(row.get("taught_wait",False))


def classify(rows,rc,forced=None):
    """A valid outcome requires a complete, successful controlled play journal."""
    if not all(isinstance(row, dict) for row in rows):
        return AttemptResult("program_failed", reason="invalid_row")
    final=next((x for x in reversed(rows) if x.get("event")=="series_end"),None)
    start=next((x for x in rows if x.get("event")=="start"),None)
    pause=bool(final and final.get("paused") is True)
    if forced and forced in DISRUPTED:
        return AttemptResult(forced,paused=pause)
    if rc!=0 or not final or not start or rows[-1] is not final:
        return AttemptResult("program_failed",paused=pause,reason="incomplete_journal")
    if final.get("reason") in ("f9","focus_lost","stop_requested"):
        why=forced or ("f9" if final["reason"]=="f9" else "focus_lost" if final["reason"]=="focus_lost" else "program_failed")
        if why!="stuck":
            return AttemptResult(why,paused=pause)
    if not pause:
        return AttemptResult("pause_failed",reason="pause_not_confirmed")
    end=next((x for x in reversed(rows) if x.get("event")=="route_end"),None)
    events=[r.get("event") for r in rows]
    if events.count("start")!=1 or events.count("series_end")!=1 or events.count("route_end")>1:
        return AttemptResult("program_failed",paused=True,reason="ambiguous_journal")
    mission=[]
    for row in rows:
        if row.get("event")=="mission":
            mission.append(row)
        elif row is end and "mission" in row:
            # Distinguish an absent mission from a malformed embedded snapshot.
            mission.append(row["mission"] if isinstance(row["mission"],dict) else {})
    completed=known_incomplete=False
    for row in mission:
        if row.get("complete") is False:
            if completed:
                return AttemptResult("program_failed",paused=True,reason="ambiguous_completion")
            known_incomplete=True
        elif row.get("complete") is True:
            completed=True
    if completed and (forced=="stuck" or "interaction_failed" in events
                      or end and (end.get("over") is True or end.get("lost") is True or end.get("unresolved"))):
        return AttemptResult("program_failed",paused=True,reason="ambiguous_completion")
    if forced=="stuck":
        outcome="stuck"
    elif end and end.get("over") is True:
        outcome="caught"
    elif completed:
        outcome="mission_completed"
    elif "interaction_failed" in events:
        outcome="interaction_failed"
    elif end and end.get("lost") is True:
        outcome="route_lost"
    elif end and end.get("unresolved"):
        outcome="unresolved"
    elif end:
        if end.get("done") is not True:
            return AttemptResult("program_failed",paused=True,reason="unknown_end")
        outcome="route_done"
    elif final.get("reason")=="time_limit":
        outcome="time_limit"
    elif "hide_failed" in events:          # сбой укрытия закончил попытку, только если после него не играли дальше
        outcome="hide_failed"
    elif final.get("finished")==NOT_FOUND:
        outcome="route_lost"
    else:
        return AttemptResult("program_failed",paused=True,reason="unknown_end")
    def numbers(rows,name):
        return [r[name] for r in rows if type(r.get(name)) in (int,float) and math.isfinite(r[name])]
    nodes=numbers([r for r in rows if r.get("event") in ("follow","route_end")],"place")
    seen=numbers([r for r in rows if r.get("event")=="follow" and r.get("points")],"place")
    mission_rows=mission
    confirmed=[r["node"] for r in rows if r.get("event")=="interaction_confirmed"
               and type(r.get("node")) is int and r["node"]>=0]
    breakers,ids=_breaker_snapshots(mission_rows)
    finish=end.get("t") if end and outcome!="stuck" else final.get("end_t",final.get("t"))
    if not all(type(v) in (float,int) and math.isfinite(v) for v in (start.get("t"),finish)) or finish<start["t"]:
        return AttemptResult("program_failed",paused=True,reason="invalid_time")
    elapsed=max(0.,float(finish)-float(start["t"]))
    return AttemptResult(outcome,elapsed,max(nodes) if nodes else None,
                         breakers,paused=True,breaker_ids=ids,
                         last_place=nodes[-1] if nodes else None, mission_completed=True if completed else False if known_incomplete else None,
                         last_confirmed_node=confirmed[-1] if confirmed else None,
                         seen_node=max(seen) if seen else None)


def until(text, now):
    """Ближайшие ЧЧ:ММ: серия, начатая вечером, может кончиться после полуночи."""
    at=datetime.strptime(text,"%H:%M")
    at=now.replace(hour=at.hour,minute=at.minute,second=0,microsecond=0)
    return at if at>now else at+timedelta(days=1)


def normalize_arms(argv):
    """Argparse normally treats quoted '--flag' as a new option."""
    result=[]
    i=0
    while i<len(argv):
        arg=argv[i]
        if arg in ("--a","--b") and i+1<len(argv):
            result.append(arg+"="+argv[i+1])
            i+=2
        else:
            result.append(arg)
            i+=1
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,help="только чтение сохранённой серии; без игры")
    parser.add_argument("--a",default="")
    parser.add_argument("--b",default="--alarm-hide")
    parser.add_argument("--pairs",type=int,default=10)
    parser.add_argument("--minutes",type=float,default=8.)
    parser.add_argument("--route",default="routes/west_arcade",help="записанный маршрут")
    parser.add_argument("--folder",type=Path,help="существующая/новая папка внутри runs/")
    parser.add_argument("--until",help="не начинать попытки после ближайших ЧЧ:ММ")
    parser.add_argument("--reset-retries",action="store_true",help="после ручной проверки разрешить ещё до трёх срывов или потерь на старте")
    args=parser.parse_args(normalize_arms(sys.argv[1:]))
    if args.report:
        try:
            print(json.dumps(read_report(args.report), ensure_ascii=False, indent=2))
        except (ValueError,OSError,RuntimeError,TypeError) as exc:
            raise SystemExit(str(exc))
        return
    try:
        config=Config(arm_flags(args.a),arm_flags(args.b),args.pairs,args.minutes,args.route)
        cutoff=until(args.until,datetime.now()) if args.until else None
        if not (ROOT/args.route/"route.json").is_file():
            raise ValueError(f"Нет записанного маршрута: {args.route}")
        folder=(args.folder or ROOT/"runs"/time.strftime("series_%Y%m%d_%H%M%S")).resolve()
        if folder==ROOT/"runs" or not folder.is_relative_to((ROOT/"runs").resolve()):
            raise ValueError("--folder должна быть отдельной папкой внутри runs/")
    except ValueError as exc:
        parser.error(str(exc))
    from bot.series_live import LiveBackend
    print("Серия:",folder,"F9 — остановка; runs/stop — между попытками.",flush=True)
    try:
        result=run(folder,config,LiveBackend(ROOT,args.route),fingerprint=lambda:capture(ROOT,config),between_stop=lambda:(ROOT/"runs"/"stop").exists(),
                   time_over=lambda: cutoff is not None and datetime.now()>=cutoff,
                   reset_retries=args.reset_retries)
    except (ValueError,RuntimeError) as exc:
        raise SystemExit(str(exc))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
