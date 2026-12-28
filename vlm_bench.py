"""GP-20: separate, offline perception benchmark; no controller or network calls.

The explicitly supplied local adapter speaks JSONL on stdin/stdout. See docs/VLM_BENCH.md.
"""
import argparse
import base64
import hashlib
import io
import json
import math
import os
import platform
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict

import psutil
from PIL import Image

PROTOCOL = 1
FIELDS = {
    "scene": {"play", "hiding", "watch", "menu", "gameover", "other", "unknown"},
    "threat": {"present", "absent", "unknown"},
    "side": {"left", "center", "right", "none", "unknown"},
    "prompt": {"hide", "exit", "interact", "none", "unknown"},
    "breaker": {"active", "inactive", "visible", "absent", "unknown"},
}
PROMPT = ("Classify this game screenshot. Return exactly one JSON object with these fields and allowed values: "
          + json.dumps({k: sorted(v) for k, v in FIELDS.items()}, sort_keys=True)
          + ". Threat means a visible enemy, not a poster, shadow or decoration. Side is the closest visible "
            "enemy's image third, none if absent. Prompt means the visible on-screen action prompt. "
            "Breaker active means it is actionable now, inactive means visibly not actionable, visible "
            "means its state is uncertain. Use unknown whenever evidence is unclear. Never output commands, "
            "keys, or control decisions.")
RESOLUTION = (512, 320)
SPEED_FRAMES = 20
WARMUPS = 1
MAX_MODEL_MB = 2500       # decimal MB, conservative vs 2.5 GiB
MIN_FREE_MB = 2000
MAX_RESPONSE = 8192
MAX_FILE_BYTES = 16_000_000
REQUEST_DEADLINE_MS = 1500
WARMUP_DEADLINE_MS = 30_000
SPEED_LIMIT_MS = 1000
REFLEX_LIMIT_MS = 200
POLL = .025


class BenchError(ValueError):
    pass


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def executable_hash(path):
    try:
        return file_hash(path)
    except OSError as e:
        # A Microsoft Store Python is started through an alias that cannot be read
        # as a file. For our own interpreter the real file is known; others are refused.
        if Path(path) == Path(sys.executable).resolve():
            return file_hash(psutil.Process().exe())
        raise BenchError("cannot read the executable; use its real path or a venv, not an app alias") from e


def local_file(root, name, *, contained=False):
    if not isinstance(name, str) or not name or "://" in name or name.startswith(("//", "\\\\")):
        raise BenchError("expected a local file")
    p = Path(name)
    if contained and (p.is_absolute() or ".." in p.parts or "\\" in name):
        raise BenchError("frame path must be relative to the frame directory")
    p = (Path(root) / p).resolve()
    if contained and not p.is_relative_to(Path(root).resolve()):
        raise BenchError("frame is outside directory")
    if not p.is_file():
        raise BenchError("missing local file; no download attempted")
    return p


def strict_json(raw):
    def pairs(xs):
        d = {}
        for k, v in xs:
            if k in d:
                raise BenchError("duplicate JSON key")
            d[k] = v
        return d
    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda v: (_ for _ in ()).throw(BenchError("non-finite JSON")))
    except (ValueError, UnicodeError) as e:
        raise BenchError("malformed JSON") from e


def prediction(obj):
    if not isinstance(obj, dict) or set(obj) != set(FIELDS):
        raise BenchError("wrong prediction fields")
    if any(not isinstance(obj[k], str) or obj[k] not in allowed for k, allowed in FIELDS.items()):
        raise BenchError("invalid prediction value")
    if obj["threat"] == "absent" and obj["side"] != "none":
        raise BenchError("absent threat must have side none")
    if obj["threat"] == "present" and obj["side"] == "none":
        raise BenchError("present threat must have a side or unknown")
    if obj["threat"] == "unknown" and obj["side"] != "unknown":
        raise BenchError("unknown threat must have side unknown")
    return obj


def parse_result(raw, job_id):
    obj = strict_json(raw)
    if (not isinstance(obj, dict) or set(obj) != {"kind", "id", "prediction"}
            or obj["kind"] != "result" or type(obj["id"]) is not int or obj["id"] != job_id):
        raise BenchError("unexpected or stale result id")
    return prediction(obj["prediction"])


def frame_record(root, name):
    p = local_file(root, name, contained=True)
    if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"} or p.stat().st_size > MAX_FILE_BYTES:
        raise BenchError("unsupported or oversized frame")
    return {"file": name, "sha256": file_hash(p)}


def freeze(root, stage, index=None, training_recordings=None):
    """Freeze frame bytes, metadata, prompt, schema and known baseline exclusions."""
    root = Path(root)
    if stage not in {"speed", "accuracy"}:
        raise BenchError("unknown stage")
    training = training_recordings or []
    if not isinstance(training, list) or not all(isinstance(s, str) and s for s in training):
        raise BenchError("invalid training recording list")
    if stage == "speed":
        if index is not None:
            raise BenchError("speed uses exactly 20 images in its directory")
        files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                       if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
        if len(files) != SPEED_FRAMES:
            raise BenchError("speed directory must contain exactly 20 images")
        frames = [frame_record(root, f) for f in files]
        if len({r["sha256"] for r in frames}) != SPEED_FRAMES:
            raise BenchError("speed frames must be distinct")
    else:
        if not isinstance(index, list) or not index or not training:
            raise BenchError("accuracy needs a labeled index and explicit YOLO training recording IDs")
        frames = []
        seen_files, seen_times = set(), set()
        for r in index:
            if not isinstance(r, dict) or set(r) != {"file", "recording", "encounter", "t_ms", "truth"}:
                raise BenchError("bad labeled frame record")
            rec, enc, stamp = r["recording"], r["encounter"], r["t_ms"]
            if not isinstance(rec, str) or not rec or not isinstance(enc, str) or not enc or type(stamp) is not int or stamp < 0:
                raise BenchError("invalid recording, encounter or time")
            if rec in training:
                raise BenchError("evaluation recording was used in YOLO training")
            fr = frame_record(root, r["file"])
            if fr["file"] in seen_files or (rec, enc, stamp) in seen_times:
                raise BenchError("duplicate frame or encounter timestamp")
            seen_files.add(fr["file"]); seen_times.add((rec, enc, stamp))
            frames.append({**fr, "recording": rec, "encounter": enc, "t_ms": stamp, "truth": prediction(r["truth"])})
        frames.sort(key=lambda r: (r["recording"], r["encounter"], r["t_ms"]))
    manifest = {"protocol": PROTOCOL, "stage": stage, "resolution": list(RESOLUTION),
                "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
                "training_recordings": sorted(set(training)), "frames": frames}
    return {**manifest, "manifest_sha256": digest(manifest)}


def validate_manifest(manifest, root):
    try:
        payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        if digest(payload) != manifest["manifest_sha256"]:
            raise BenchError("manifest hash mismatch")
        if manifest["stage"] == "speed":
            expected = freeze(root, "speed", training_recordings=manifest["training_recordings"])
        else:
            index = [{k: v for k, v in row.items() if k != "sha256"} for row in manifest["frames"]]
            expected = freeze(root, "accuracy", index, manifest["training_recordings"])
        if expected != manifest:
            raise BenchError("manifest or frame bytes changed")
    except (KeyError, TypeError, AttributeError) as e:
        raise BenchError("invalid manifest") from e


def preflight(config, root):
    required = {"arm", "runtime", "quantization", "threads", "command", "artifacts"}
    if not isinstance(config, dict) or set(config) != required:
        raise BenchError("invalid arm config fields")
    if any(not isinstance(config[k], str) or not config[k].strip() for k in ("arm", "runtime", "quantization")):
        raise BenchError("name, runtime version and quantization required")
    if type(config["threads"]) is not int or config["threads"] not in (1, 2, 4):
        raise BenchError("threads must be 1, 2 or explicitly 4")
    command = config["command"]
    if not isinstance(command, list) or not command or not all(isinstance(x, str) and x for x in command):
        raise BenchError("command must be an explicit argv list")
    exe = local_file(root, command[0])
    artifacts = config["artifacts"]
    if not isinstance(artifacts, list) or not artifacts:
        raise BenchError("pin at least the adapter and all required local model files")
    hashes = []
    for artifact in artifacts:
        if not isinstance(artifact, dict) or set(artifact) != {"path", "sha256"}:
            raise BenchError("invalid artifact record")
        actual = file_hash(local_file(root, artifact["path"]))
        if actual != artifact["sha256"]:
            raise BenchError("runtime/model artifact hash mismatch")
        hashes.append(actual)
    # Path/argv are bound by hash but never copied into output reports.
    identity = {k: config[k] for k in ("arm", "runtime", "quantization", "threads")}
    identity.update({"artifact_sha256": hashes, "executable_sha256": executable_hash(exe),
                     "argv_sha256": digest(command), "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
                     "resolution": list(RESOLUTION), "max_tokens": 96, "context": 1024, "seed": 0})
    # Do not resolve the invocation path: a Python venv may use a symlink to
    # its base executable but relies on the venv path to locate its packages.
    return [os.path.abspath(Path(root) / command[0]), *command[1:]], identity


def encode_frame(path, expected_sha):
    with Path(path).open("rb") as f:
        raw = f.read(MAX_FILE_BYTES+1)
    if len(raw)>MAX_FILE_BYTES or hashlib.sha256(raw).hexdigest() != expected_sha:
        raise BenchError("frame changed after preflight")
    with Image.open(io.BytesIO(raw)) as im:
        if im.width * im.height > 16_000_000:
            raise BenchError("oversized decoded frame")
        # Game-only frames must already be cropped to intended view; same transform for every arm.
        canvas = im.convert("RGB").resize(RESOLUTION, Image.Resampling.BILINEAR)
        buf = io.BytesIO(); canvas.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Worker:
    """One persistent local subprocess, one request at a time; bound output/deadline.

    Resource measurements are sampled (conservative sum RSS across process tree), not
    OS-enforced instantaneous limits. Abort and kill the observed tree on breach.
    """
    def __init__(self, command, root, threads, limit_mb, min_free_mb):
        self.proc = None; self.seen = {}; self.messages = queue.Queue(maxsize=1)
        self.peak = 0.; self.low_free = math.inf; self.peak_system_used = 0.; self.sample_count = 0; self.cpu_s = 0.
        self.limit, self.min_free = limit_mb, min_free_mb
        self.started = time.perf_counter()
        self.sample()
        env = {k: v for k, v in os.environ.items() if k.upper() in {
            "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE",
            "APPDATA", "LOCALAPPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)", "PATHEXT", "SYSTEMDRIVE", "HOMEDRIVE", "HOMEPATH"}}
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                    "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
                    "OPENBLAS_NUM_THREADS": str(threads), "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"})
        try:
            self.proc = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, shell=False, bufsize=-1)
            self.root_process = psutil.Process(self.proc.pid)
            self.seen[self.proc.pid] = self.root_process
            self.reader = threading.Thread(target=self._read, daemon=True); self.reader.start()
        except Exception:
            self.close()
            raise

    def _read(self):
        try:
            while True:
                line = self.proc.stdout.readline(MAX_RESPONSE + 1)
                if not line or len(line) > MAX_RESPONSE or not line.endswith(b"\n"):
                    self.messages.put_nowait(None); return
                self.messages.put_nowait(line)
        except (OSError, ValueError, queue.Full):
            # Excess unsolicited output cannot accumulate; the next request fails on id/deadline.
            return

    def sample(self):
        vm = psutil.virtual_memory()
        self.low_free = min(self.low_free, vm.available / 1e6)
        self.peak_system_used = max(self.peak_system_used, (vm.total - vm.available) / 1e6)
        self.sample_count += 1
        rss = cpu = 0
        if self.proc is not None:
            try:
                for child in self.root_process.children(recursive=True): self.seen[child.pid] = child
            except psutil.NoSuchProcess:
                pass
            for child in list(self.seen.values()):
                try:
                    rss += child.memory_info().rss
                    ct = child.cpu_times(); cpu += ct.user + ct.system
                except psutil.NoSuchProcess:
                    pass
                except psutil.AccessDenied as e:
                    raise BenchError("cannot measure model process") from e
        self.peak = max(self.peak, rss / 1e6); self.cpu_s = max(self.cpu_s, cpu)
        if self.low_free < self.min_free:
            raise BenchError("available system memory fell below reserved minimum")
        if self.peak > self.limit:
            raise BenchError("model process tree exceeded memory limit")

    def request(self, obj, deadline):
        if self.proc.poll() is not None:
            raise BenchError("adapter exited")
        if time.perf_counter() >= deadline:
            raise BenchError("stale result")
        # A broken adapter may stop reading stdin; writer thread prevents pipe deadlock.
        failed = threading.Event()
        def write():
            try:
                self.proc.stdin.write(canonical(obj) + b"\n"); self.proc.stdin.flush()
            except (OSError, ValueError):
                failed.set()
        threading.Thread(target=write, daemon=True).start()
        while True:
            self.sample()
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise BenchError("timeout")
            try:
                raw = self.messages.get(timeout=min(POLL, remaining))
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise BenchError("adapter exited")
                if failed.is_set():
                    raise BenchError("adapter pipe failed")
                continue
            self.sample()
            if time.perf_counter() > deadline:
                raise BenchError("timeout")
            if raw is None:
                raise BenchError("adapter ended or oversized response")
            return raw

    def close(self):
        if self.proc is None:
            return
        try:
            for child in self.root_process.children(recursive=True): self.seen[child.pid] = child
        except (AttributeError, psutil.Error):
            pass
        for child in reversed(list(self.seen.values())):
            try: child.kill()
            except psutil.NoSuchProcess: pass
        if self.proc.poll() is None: self.proc.kill()
        self.proc.wait(timeout=5)
        _, alive = psutil.wait_procs(list(self.seen.values()), timeout=3)
        if alive:
            raise BenchError("adapter process cleanup could not be verified")
        for stream in (self.proc.stdin, self.proc.stdout):
            stream.close()
        if hasattr(self, "reader"):
            self.reader.join(timeout=.5)

    def report(self):
        elapsed = max(time.perf_counter() - self.started, .001)
        return {"peak_working_set_mb": round(self.peak,3), "min_available_mb": round(self.low_free,3),
                "peak_system_used_mb": round(self.peak_system_used,3), "samples": self.sample_count,
                "sample_interval_target_ms": POLL * 1000,
                "cpu_seconds_sampled": round(self.cpu_s,3), "cpu_pct_one_core_sampled": round(100*self.cpu_s/elapsed,2),
                "memory_limit_mb": self.limit, "min_free_limit_mb": self.min_free}


def percentiles(values):
    ordered = sorted(values)
    return {"n": len(ordered), **{f"p{p}": round(ordered[max(0, math.ceil(len(ordered)*p/100)-1)], 3) if ordered else None
                                    for p in (50,95,99)}}


def accuracy(rows):
    scores = {}
    for field in FIELDS:
        known = [r for r in rows if r.get("truth") and r["truth"][field] != "unknown"]
        right = sum(r.get("prediction") is not None and r["prediction"][field] == r["truth"][field] for r in known)
        abstained = sum(r.get("prediction") is None or r["prediction"][field] == "unknown" for r in known)
        scores[field] = {"correct": right, "total": len(known), "accuracy": right/len(known) if known else None,
                         "missing_or_abstained": abstained}
    for field, positive, negative, name in [("threat", {"present"}, {"absent"}, "threat"),
                                           ("prompt", {"hide","exit","interact"}, {"none"}, "interaction")]:
        tp=fp=fn=tn=unknown=negative_unknown=0
        for r in rows:
            if not r.get("truth") or r["truth"][field] not in positive | negative: continue
            actual=r["truth"][field] in positive
            pred=(r.get("prediction") or {}).get(field,"unknown")
            if pred in positive:
                if actual: tp += 1
                else: fp += 1
            elif actual: fn += 1
            elif pred in negative: tn += 1
            else: negative_unknown += 1
            if pred == "unknown": unknown += 1
        scores.setdefault(name, {}).update({"tp":tp,"fp":fp,"fn":fn,"tn":tn,"unknown":unknown,
                                            "negative_unknown":negative_unknown,
                                            "precision":tp/(tp+fp) if tp+fp else None,
                                            "recall":tp/(tp+fn) if tp+fn else None})
    known = [r for r in rows if r.get("truth") and all(r["truth"][k] != "unknown" for k in FIELDS)]
    correct = sum(r.get("prediction") == r["truth"] for r in known)
    scores["joint_exact"] = {"correct": correct, "total": len(known), "accuracy": correct/len(known) if known else None}
    return scores


def reactions(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["recording"], r["encounter"])].append(r)
    delays=[]; missed=0
    for group in groups.values():
        positive=[r for r in group if r["truth"]["threat"]=="present"]
        if not positive: continue
        start=positive[0]["t_ms"]
        detections=[r["t_ms"] + r.get("age_ms", r["ms"]) - start for r in positive
                    if r.get("prediction") and r["prediction"]["threat"]=="present"]
        if detections: delays.append(min(detections))
        else: missed+=1
    return {"detected_encounters":len(delays),"missed_encounters":missed,"frame_to_result_reaction_ms":percentiles(delays)}


def run(manifest, root, config, config_root, *, timeout_ms=REQUEST_DEADLINE_MS, min_free_mb=MIN_FREE_MB,
        limit_mb=MAX_MODEL_MB, timing="single", speed_receipt=None, warmup_timeout_ms=WARMUP_DEADLINE_MS):
    validate_manifest(manifest, root)
    command, identity = preflight(config, config_root)
    if timing not in {"single", "sequence"} or (timing=="sequence" and manifest["stage"]!="accuracy"):
        raise BenchError("sequence requires labeled accuracy frames")
    if manifest["stage"] == "accuracy":
        if (not isinstance(speed_receipt,dict) or speed_receipt.get("report_sha256") != digest({k:v for k,v in speed_receipt.items() if k!="report_sha256"})
                or speed_receipt.get("identity") != identity
                or speed_receipt.get("stage") != "speed" or speed_receipt.get("error") is not None
                or speed_receipt.get("eligible_for_accuracy") is not True
                or speed_receipt.get("counts",{}).get("valid") != SPEED_FRAMES
                or speed_receipt.get("latency_ms",{}).get("n") != SPEED_FRAMES
                or not isinstance(speed_receipt.get("latency_ms",{}).get("p95"),(int,float))
                or not 0 <= speed_receipt["latency_ms"]["p95"] <= SPEED_LIMIT_MS
                or speed_receipt.get("resources",{}).get("memory_limit_mb") != limit_mb
                or speed_receipt.get("resources",{}).get("min_free_limit_mb") != min_free_mb
                or speed_receipt["resources"].get("peak_working_set_mb",math.inf) > limit_mb
                or speed_receipt["resources"].get("min_available_mb",-1) < min_free_mb):
            raise BenchError("run and pass the 20-frame speed screen for this exact arm first")
    worker=None; rows=[]; cold=None; warm=None; error=None; warmups=0
    frames=manifest["frames"]
    if timing == "sequence":
        groups = defaultdict(list)
        for fr in frames:
            groups[(fr["recording"],fr["encounter"])].append(fr["t_ms"])
        durations = [max(xs)-min(xs) for xs in groups.values()]
        if max(durations)>120_000 or sum(durations)>1_800_000:
            raise BenchError("sequence duration exceeds 2 minutes per encounter or 30 minutes total")
    start=time.perf_counter()
    group_key=None; group_start=None; group_stamp=0
    try:
        worker=Worker(command,config_root,config["threads"],limit_mb,min_free_mb)
        init={"kind":"init","protocol":PROTOCOL,"prompt":PROMPT,"resolution":list(RESOLUTION),
              "threads":config["threads"],"max_tokens":96,"context":1024,"seed":0}
        ready=strict_json(worker.request(init,start+120))
        if ready != {"kind":"ready","protocol":PROTOCOL}:
            raise BenchError("invalid ready handshake")
        cold=(time.perf_counter()-start)*1000
        def infer(row, ident, taken, limit=timeout_ms):
            t=time.perf_counter()
            deadline=taken+limit/1000
            if t>=deadline: raise BenchError("stale result")
            payload=encode_frame(local_file(root,row["file"],contained=True),row["sha256"])
            raw=worker.request({"kind":"frame","id":ident,"jpeg_base64":payload},deadline)
            pred=parse_result(raw,ident)
            end=time.perf_counter()
            if end>deadline: raise BenchError("stale result")
            return pred,(end-t)*1000,(end-taken)*1000
        _,warm,_=infer(frames[0],0,time.perf_counter(),warmup_timeout_ms); warmups=1
        i=0
        while i<len(frames):
            fr=frames[i]; taken=time.perf_counter()
            if timing=="sequence":
                key=(fr["recording"],fr["encounter"])
                if key!=group_key:
                    group_key=key; group_start=taken; group_stamp=fr["t_ms"]
                due=group_start+(fr["t_ms"]-group_stamp)/1000
                while time.perf_counter()<due:
                    worker.sample(); time.sleep(min(POLL,max(0,due-time.perf_counter())))
                # No replay backlog: while blocked, retain only the latest scheduled frame.
                while i+1<len(frames) and (frames[i+1]["recording"],frames[i+1]["encounter"])==key and group_start+(frames[i+1]["t_ms"]-group_stamp)/1000<=time.perf_counter():
                    rows.append({**frames[i],"status":"dropped","prediction":None,"ms":None}); i+=1
                fr=frames[i]; taken=group_start+(fr["t_ms"]-group_stamp)/1000
            pred,ms,age=infer(fr,i+1,taken)
            rows.append({**fr,"status":"valid","prediction":pred,"ms":round(ms,3),"age_ms":round(age,3)})
            i+=1
    except (BenchError,OSError,psutil.Error,subprocess.SubprocessError,Image.DecompressionBombError) as e:
        # No raw response, argv, path, environment, image, or stderr in the report.
        error=str(e) if isinstance(e,BenchError) else type(e).__name__
    finally:
        if worker:
            try: worker.close()
            except (BenchError,psutil.Error,subprocess.SubprocessError,OSError): error="adapter process cleanup could not be verified"
    failed_at = len(rows) if warmups and len(rows)<len(frames) else None
    if error == "timeout": status = "timeout"
    elif error == "stale result" or error == "unexpected or stale result id": status = "stale"
    elif error in {"wrong prediction fields", "invalid prediction value", "malformed JSON",
                  "absent threat must have side none", "present threat must have a side or unknown",
                  "unknown threat must have side unknown"}: status = "invalid"
    else: status = "failed"
    while len(rows)<len(frames):
        rows.append({**frames[len(rows)],"status":status if len(rows)==failed_at else "unprocessed",
                     "prediction":None,"ms":None})
    counts=Counter({k:0 for k in ("valid","dropped","failed","timeout","stale","invalid","unprocessed")})
    counts.update(r["status"] for r in rows); counts["warmup"]=warmups
    counts["abstaining_frames"]=sum(r.get("prediction") is not None and "unknown" in r["prediction"].values() for r in rows)
    lat=percentiles([r["age_ms"] for r in rows if r["status"]=="valid"])
    report={"protocol":PROTOCOL,"manifest_sha256":manifest["manifest_sha256"],"stage":manifest["stage"],"identity":identity,
            "host":{"os":platform.system(),"os_release":platform.release(),"architecture":platform.machine(),
                    "python":platform.python_version(),"logical_cpus":psutil.cpu_count(),
                    "physical_cpus":psutil.cpu_count(logical=False),"ram_mb":round(psutil.virtual_memory().total/1e6)},
            "timing":timing,"cold_ms":cold,"warmup_ms":warm,"counts":dict(counts),"latency_ms":lat,
            "resources":worker.report() if worker else None,"error":error,"timeout_ms":timeout_ms,
            "warmup_timeout_ms":warmup_timeout_ms,
            "eligible_for_accuracy":manifest["stage"]=="speed" and not error and counts["valid"]==SPEED_FRAMES and lat["p95"]<=SPEED_LIMIT_MS,
            "reflex_latency_target_met":not error and counts["valid"]==len(frames) and lat["p95"] is not None and lat["p95"]<=REFLEX_LIMIT_MS,
            "rows":[{k:v for k,v in row.items() if k!="file"} for row in rows]}
    if manifest["stage"]=="accuracy":
        report["speed_receipt_sha256"]=speed_receipt["report_sha256"]
        report["speed_manifest_sha256"]=speed_receipt["manifest_sha256"]
        report["accuracy"]=accuracy(rows)
        if timing=="sequence":report["encounters"]=reactions(rows)
    return {**report,"report_sha256":digest(report)}


def read_json(path):
    return strict_json(Path(path).read_bytes())


def write_json(path, obj):
    # Never overwrite previously frozen evidence or results.
    with Path(path).open("x",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("freeze");a.add_argument("stage",choices=("speed","accuracy"));a.add_argument("frames",type=Path);a.add_argument("manifest",type=Path)
    a.add_argument("--index",type=Path);a.add_argument("--training-recordings",type=Path)
    r=sub.add_parser("run");r.add_argument("manifest",type=Path);r.add_argument("frames",type=Path);r.add_argument("arm",type=Path);r.add_argument("output",type=Path)
    r.add_argument("--timing",choices=("single","sequence"),default="single");r.add_argument("--speed-receipt",type=Path)
    args=p.parse_args(argv)
    try:
        if args.action=="freeze":
            m=freeze(args.frames,args.stage,read_json(args.index) if args.index else None,
                     read_json(args.training_recordings) if args.training_recordings else None)
            write_json(args.manifest,m); print(f"Frozen {len(m['frames'])} frames: {m['manifest_sha256']}")
        else:
            if args.output.exists(): raise BenchError("output already exists")
            result=run(read_json(args.manifest),args.frames,read_json(args.arm),args.arm.resolve().parent,
                       timing=args.timing,speed_receipt=read_json(args.speed_receipt) if args.speed_receipt else None)
            write_json(args.output,result)
            print(json.dumps({k:v for k,v in result.items() if k not in {"rows","identity"}},indent=2,ensure_ascii=False))
            return 1 if result["error"] else 0
    except (BenchError,OSError,psutil.Error) as e:
        p.exit(2, f"Benchmark stopped: {e}\n")
    return 0


if __name__=="__main__": raise SystemExit(main())
