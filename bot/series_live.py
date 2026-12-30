"""Windows-only process adapter for the tested A/B scheduler."""
from dataclasses import replace
from pathlib import Path
import ctypes
import json
import os
import subprocess
import sys
import time

import cv2
import psutil

from bot.games.fnaf import PROFILE
from bot.game import GameWindow
from bot.reflex import ReflexObserver, playing
from bot.series_control import request, reason
from drive import Drive
from series import AttemptResult, JournalState, Stuck, classify
from bot.series_provenance import snapshot_route

POLL = .05
STOP_GRACE = 8.


class JournalTail:
    def __init__(self,path):
        self.path=Path(path)
        self.offset=0
        self.partial=b""
        self.rows=[]
        self.state=JournalState()

    def read(self):
        if not self.path.exists():
            return
        with self.path.open("rb") as file:
            file.seek(self.offset)
            data=self.partial+file.read()
            self.offset=file.tell()
        parts=data.split(b"\n")
        self.partial=parts.pop()
        for line in parts:
            row=json.loads(line)
            if not isinstance(row,dict) or not isinstance(row.get("event"),str):
                raise ValueError("invalid journal row")
            self.rows.append(row)
            self.state.feed(row)


class LiveBackend:
    def __init__(self,root,route="routes/west_arcade"):
        self.root=Path(root)
        self.route=route
        self.window=GameWindow(PROFILE.processes,PROFILE.title)
        self.eyes=ReflexObserver(PROFILE)
        self.stopped=False
        self.needs_release=False

    def stop_requested(self):
        self.stopped=self.stopped or bool(ctypes.windll.user32.GetAsyncKeyState(0x78)&0x8001)
        return self.stopped

    def _frame(self):
        if not self.window.focused():
            raise RuntimeError("focus_lost")
        image=self.window.grab()
        if not self.window.focused():
            raise RuntimeError("focus_lost")
        return image

    def _pause_state(self):
        image=self._frame()
        return self.eyes.paused(image),self.eyes.over(image),image

    def ensure_paused(self):
        # Never bring a different window to the foreground or inject into it.
        deadline=time.monotonic()+3.
        while not self.window.focused() and time.monotonic()<deadline:
            time.sleep(.1)
        if not self.window.focused():
            return False
        try:
            if self.needs_release:
                # Emergency cleanup only after our child is known gone and
                # only while the intended game window is in the foreground.
                drive=Drive(PROFILE.counts_per_degree,self.window)
                for key in ("w","a","s","d","shift","e","tab","enter","esc"):
                    drive.check()
                    drive.key(key,False)
                drive.check()
                drive.mouse(flags=0x0004)
                self.needs_release=False
            paused,over,image=self._pause_state()
            if paused or over:
                return True
            if not playing(image,PROFILE.menu_bar):
                return False
            drive=Drive(PROFILE.counts_per_degree,self.window)
            drive.run("esc:0.08 wait:0.6")
            paused,over,_=self._pause_state()
            return paused or over
        except (RuntimeError,SystemExit,OSError):
            return False

    def recover_pending(self,folder):
        stop=(folder/"stop").resolve()
        target=str(stop)
        children=[]
        for proc in psutil.process_iter(["cmdline"]):
            try:
                cmd=proc.info["cmdline"] or []
                if any(c=="--series-stop-file" and i+1<len(cmd) and cmd[i+1]==target
                       for i,c in enumerate(cmd)) and any(
                           Path(c).name in ("reload.py","play.py") for c in cmd):
                    children.append(proc)
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                continue
        if children:
            request(stop,"interrupted")
            _,alive=psutil.wait_procs(children,timeout=STOP_GRACE)
            if not alive:
                self.needs_release=True
            return not alive
        return True

    def _run_child(self,folder,script,arguments,timeout,tail=None):
        """Own one child, request cooperative stop first; never kill by name."""
        stop=(folder/"stop").resolve()
        command=[sys.executable,str(self.root/script),*arguments,
                 "--series-stop-file",str(stop)]
        started=time.monotonic()
        last_capture=float("-inf")
        capture_index=0
        requested_at=None
        forced=None
        monitor=Stuck()
        if tail is not None:
            (folder/"frames").mkdir()
        env=dict(os.environ,PYTHONIOENCODING="utf-8",PYTHONDONTWRITEBYTECODE="1")
        with (folder/(script+".log")).open("wb") as file:
            child=subprocess.Popen(command,cwd=self.root,stdout=file,stderr=subprocess.STDOUT,env=env)
            try:
                while child.poll() is None:
                    now=time.monotonic()
                    if self.stop_requested():
                        forced="f9"
                    elif reason(stop)=="f9":
                        self.stopped=True
                        forced="f9"
                    elif not self.window.focused() and forced is None:
                        forced="focus_lost"
                    elif now-started>=timeout and forced is None:
                        forced="program_failed"
                    if tail is not None and forced is None:
                        try:
                            tail.read()
                            if now-last_capture>=1.:
                                image=self._frame()
                                last_capture=now
                                height,width=image.shape[:2]
                                frame=cv2.resize(image,(min(width,320),max(1,round(height*min(width,320)/width))),
                                                 interpolation=cv2.INTER_AREA)
                                ok,encoded=cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,80])
                                if not ok:
                                    raise OSError("JPEG encoding failed")
                                (folder/"frames"/f"{capture_index:05d}.jpg").write_bytes(encoded.tobytes())
                                capture_index+=1
                                if monitor.observe(now,frame,tail.state.exempt or
                                                   not playing(image,PROFILE.menu_bar) or self.eyes.paused(image)):
                                    forced="stuck"
                        except RuntimeError as exc:
                            forced="focus_lost" if str(exc)=="focus_lost" else "program_failed"
                        except (OSError,ValueError,cv2.error):
                            forced="program_failed"
                    if forced:
                        request(stop,forced)
                        if requested_at is None:
                            requested_at=now
                        elif now-requested_at>=STOP_GRACE:
                            child.terminate()  # only this exact Popen child
                            try:
                                child.wait(timeout=3)
                            except subprocess.TimeoutExpired:
                                child.kill()
                                child.wait()
                            if forced=="stuck":
                                forced="program_failed"  # no orderly completion
                            break
                    time.sleep(POLL)
            finally:
                if child.poll() is None:
                    request(stop,"program_failed")
                    try:
                        child.wait(timeout=STOP_GRACE)
                    except subprocess.TimeoutExpired:
                        child.terminate()
                        try:
                            child.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                self.needs_release = self.needs_release or child.returncode != 0
        return child.returncode,forced

    def prepare_attempt(self,folder,provenance):
        # The seed route stays unchanged; each attempt gets independent learning.
        snapshot_route(self.root / self.route, folder / "route-input", provenance["route"])

    def run_attempt(self,folder,flags,minutes):
        if self.stop_requested():
            return AttemptResult("f9",paused=self.ensure_paused())
        if not self.window.focused():
            return AttemptResult("focus_lost",paused=self.ensure_paused())
        rc,forced=self._run_child(folder,"reload.py",[],180.)
        if forced=="f9" or reason(folder/"stop")=="f9":
            self.stopped=True
            return AttemptResult("f9",paused=self.ensure_paused())
        if rc or forced:
            return AttemptResult(forced if forced in ("focus_lost","f9") else "reload_failed",
                                 paused=self.ensure_paused())
        try:
            paused,_,_=self._pause_state()
        except RuntimeError:
            return AttemptResult("focus_lost",paused=self.ensure_paused())
        if not paused:
            return AttemptResult("reload_failed",paused=self.ensure_paused(),reason="reload_pause_missing")
        if self.stop_requested():
            return AttemptResult("f9",paused=True)
        journal=(folder/"play.jsonl").resolve()
        tail=JournalTail(journal)
        args=["--game","fnaf","--offline","--route",str((folder/"route-input").resolve()),"--control","--now",
              "--minutes",str(minutes),"--series-log",str(journal),*flags]
        rc,forced=self._run_child(folder,"play.py",args,minutes*60+150.,tail)
        try:
            tail.read()
            if tail.partial:
                raise ValueError("unfinished journal row")
            if forced not in ("f9","focus_lost","program_failed"):
                receipt=json.loads(journal.with_suffix(".status.json").read_text(encoding="utf-8"))
                if receipt!={"version":1,"journal_complete":True}:
                    raise ValueError("journal not flushed")
            result=classify(tail.rows,rc,forced=forced)
        except (OSError,ValueError,TypeError,KeyError):
            result=AttemptResult("program_failed",reason="invalid_journal")
        if result.outcome=="f9" or reason(folder/"stop")=="f9" or self.stopped:
            self.stopped=True
            result=replace(result,outcome="f9")
        # Child's receipt and a fresh independent focus/pause check are both
        # required. Failure to verify changes a valid result into disruption.
        paused=self.ensure_paused()
        if not paused:
            return replace(result,outcome="pause_failed",paused=False,reason=result.outcome)
        return replace(result,paused=True)
