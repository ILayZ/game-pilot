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

ROOT = Path(__file__).resolve().parent
VALID = {"mission_completed", "interaction_failed", "hide_failed", "unresolved", "caught", "route_lost", "route_done", "time_limit", "stuck"}
NOT_FOUND = "место на маршруте не найдено"      # play.py: дорогу не нашли ни разу, route_end при этом нет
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
    breaker_ids: tuple | list = ()
    last_place: float | None = None
    last_confirmed_node: int | None = None
    mission_completed: bool = False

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


def _receipt(folder, config):
    row=read_json(folder/"attempt.json")
    if (row.get("version")!=1 or type(row.get("slot")) is not int
            or not 0 <= row["slot"] < len(config.order)
            or row.get("arm") != config.order[row["slot"]]
            or type(row.get("sequence")) is not int or row["sequence"] < 1
            or folder.name != f'{row["sequence"]:06d}'):
        raise ValueError(f"Некорректная попытка: {folder.name}")
    return row


def _finish(folder, result, root):
    atomic_json(folder/"result.json",asdict(result))
    target=root/("valid" if result.outcome in VALID else "disrupted")/folder.name
    if target.exists():
        raise ValueError("Повтор результата попытки")
    folder.rename(target)


def _records(root, config):
    rows=[]
    for category in ("valid","disrupted"):
        for folder in sorted((root/category).iterdir()):
            row=_receipt(folder,config)
            result=AttemptResult(**read_json(folder/"result.json"))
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


def summarize(rows):
    report={}
    for arm in ("A","B"):
        samples=[r for a,r in rows if a==arm and r.outcome in VALID]
        def median(name):
            known=[getattr(r,name) for r in samples if getattr(r,name) is not None]
            return statistics.median(known) if known else None
        report[arm]=dict(n=len(samples),outcomes=dict(sorted(Counter(r.outcome for r in samples).items())),
                         median_confirmed_node=median("last_confirmed_node"),
                         median_seconds=median("seconds"),median_furthest_node=median("furthest_node"),
                         median_breakers=median("breakers"),breaker_counts=[r.breakers for r in samples],
                         breaker_ids=dict(Counter(b for r in samples for b in set(r.breaker_ids))))
    a,b=report["A"],report["B"]
    def close(name,minimum):
        x,y=a[name],b[name]
        return x is None or y is None or abs(x-y) <= max(minimum,.1*max(abs(x),abs(y)))
    result_close=(close("median_seconds",10.) and close("median_furthest_node",10.)
                  and close("median_breakers",.5)
                  and abs(a["outcomes"].get("route_done",0)-b["outcomes"].get("route_done",0))<=1)
    report["interpretation"]=("Разницы не видно (мало попыток или близкие результаты)."
                              if min(a["n"],b["n"]) < 5 or result_close else
                              "Видно описательное различие; статистическая надёжность не доказана.")
    return report


def run(root, config, backend, *, between_stop=lambda:False, time_over=lambda:False,
        reset_retries=False):
    """Resume exact slot order; only validated outcomes consume a slot."""
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    with locked(root):
        manifest=root/"series.json"
        if manifest.exists():
            if read_json(manifest)!=config.as_json():
                raise ValueError("Параметры существующей серии изменены")
        else:
            atomic_json(manifest,config.as_json())
        for part in ("pending","valid","disrupted"):
            (root/part).mkdir(exist_ok=True)
        for folder in sorted((root/"pending").iterdir()):
            if folder.name.startswith(".") and folder.name.endswith(".preparing"):
                abandoned=root/"abandoned-preparations"
                abandoned.mkdir(exist_ok=True)
                folder.rename(abandoned/(folder.name+"."+str(time.time_ns())))
                continue  # no child can start before atomic rename
            _receipt(folder,config)
            if not backend.recover_pending(folder):
                raise RuntimeError("Предыдущий процесс ещё работает; новая попытка не начата")
            if (folder/"result.json").exists():
                result=AttemptResult(**read_json(folder/"result.json"))
            else:
                result=AttemptResult("interrupted",reason="runner_interrupted")
            _finish(folder,result,root)
        records,slot=_records(root,config)
        streak=0
        if not reset_retries:
            for _,r in reversed(records):
                if r.outcome in VALID or r.outcome=="f9":
                    break
                streak+=1
        reason="complete"
        while slot < len(config.order):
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
            arm=config.order[slot]
            sequence=len(records)+1
            folder=root/"pending"/f"{sequence:06d}"
            preparing=folder.with_name("."+folder.name+".preparing")
            preparing.mkdir()
            row=dict(version=1,sequence=sequence,slot=slot,arm=arm)
            atomic_json(preparing/"attempt.json",row)
            preparing.rename(folder)
            try:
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
            _finish(folder,result,root)
            records.append((row,result))
            if result.outcome in VALID:
                slot+=1
                streak=0
            else:
                streak+=1
            print(f"Попытка {sequence}, {arm}: {result.outcome}",flush=True)
            if result.outcome=="f9" or backend.stop_requested():
                reason="f9"
                break
            if not result.paused:
                reason="pause_unverified"
                break
        if not backend.ensure_paused() and reason!="pause_unverified":
            reason="pause_unverified"
        result=dict(reason=reason,completed_slots=slot,total_slots=len(config.order),
                    disruptions=sum(r.outcome not in VALID for _,r in records),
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
    mission=[r for r in rows if r.get("event")=="mission"]
    if end and isinstance(end.get("mission"),dict):
        mission.append(end["mission"])
    completed=any(r.get("complete") is True for r in mission)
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
    mission_rows=mission
    confirmed=[r["node"] for r in rows if r.get("event")=="interaction_confirmed"
               and type(r.get("node")) is int and r["node"]>=0]
    breakers=numbers(mission_rows,"breakers")
    ids=sorted({b for r in mission_rows if isinstance(r.get("ids"),list) for b in r["ids"] if b in ("breaker_1","breaker_2","breaker_3")})
    finish=end.get("t") if end and outcome!="stuck" else final.get("end_t",final.get("t"))
    if not all(type(v) in (float,int) and math.isfinite(v) for v in (start.get("t"),finish)) or finish<start["t"]:
        return AttemptResult("program_failed",paused=True,reason="invalid_time")
    elapsed=max(0.,float(finish)-float(start["t"]))
    return AttemptResult(outcome,elapsed,max(nodes) if nodes else None,
                         int(max(breakers)) if breakers else None,paused=True,breaker_ids=ids,
                         last_place=nodes[-1] if nodes else None, mission_completed=completed,
                         last_confirmed_node=confirmed[-1] if confirmed else None)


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
    parser.add_argument("--a",default="")
    parser.add_argument("--b",default="--alarm-hide")
    parser.add_argument("--pairs",type=int,default=10)
    parser.add_argument("--minutes",type=float,default=8.)
    parser.add_argument("--route",default="routes/west_arcade",help="записанный маршрут")
    parser.add_argument("--folder",type=Path,help="существующая/новая папка внутри runs/")
    parser.add_argument("--until",help="не начинать попытки после ближайших ЧЧ:ММ")
    parser.add_argument("--reset-retries",action="store_true",help="после ручной проверки разрешить ещё до трёх срывов")
    args=parser.parse_args(normalize_arms(sys.argv[1:]))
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
        result=run(folder,config,LiveBackend(ROOT,args.route),between_stop=lambda:(ROOT/"runs"/"stop").exists(),
                   time_over=lambda: cutoff is not None and datetime.now()>=cutoff,
                   reset_retries=args.reset_retries)
    except (ValueError,RuntimeError) as exc:
        raise SystemExit(str(exc))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
