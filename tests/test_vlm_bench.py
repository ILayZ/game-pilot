"""GP-20: synthetic frames and a local stand-in, never weights or game input."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

import vlm_bench as b


PRED = {"scene": "play", "threat": "present", "side": "left", "prompt": "none", "breaker": "absent"}
MOCK = '''import json, sys, time
mode = sys.argv[1]
for line in sys.stdin:
    msg = json.loads(line)
    if msg['kind'] == 'init':
        print(json.dumps({'kind': 'ready', 'protocol': 1}), flush=True); continue
    if mode == 'hang': time.sleep(10)
    if mode == 'slow': time.sleep(.04)
    if mode == 'invalid_after' and msg['id'] > 0: mode='invalid'
    result = {'scene':'play','threat':'present','side':'left','prompt':'none','breaker':'absent'}
    if mode == 'invalid': result['key']='E'
    print(json.dumps({'kind':'result','id':msg['id'] + (1 if mode == 'wrong' else 0), 'prediction':result}),flush=True)
'''


class Benchmark(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.frames = self.root / "frames"
        self.frames.mkdir()
        for i in range(20):
            Image.new("RGB", (40, 25), (i, 80, 90)).save(self.frames / f"{i:02}.png")
        self.mock = self.root / "fake.py"
        self.mock.write_text(MOCK, encoding="utf-8")

    def config(self, mode="good"):
        return {"arm":"mock", "runtime":"synthetic-1", "quantization":"none", "threads":1,
                "command":[sys.executable, str(self.mock), mode],
                "artifacts":[{"path":str(self.mock),"sha256":hashlib.sha256(self.mock.read_bytes()).hexdigest()}]}

    def test_freeze_is_deterministic_and_detects_changed_frame(self):
        a = b.freeze(self.frames, "speed")
        self.assertEqual(a, b.freeze(self.frames, "speed"))
        self.assertEqual(len(a["frames"]),20)
        (self.frames / "00.png").write_bytes(b"corrupt")
        with self.assertRaises(b.BenchError): b.validate_manifest(a,self.frames)

    def test_heldout_groups_exclude_training_and_require_labels(self):
        entries = [{"file":"00.png","recording":"r1","encounter":"e","t_ms":0,"truth":PRED}]
        with self.assertRaises(b.BenchError): b.freeze(self.frames,"accuracy",entries,["r1"])
        m=b.freeze(self.frames,"accuracy",entries,["training-only"])
        self.assertEqual(m["frames"][0]["truth"],PRED)
        with self.assertRaises(b.BenchError): b.freeze(self.frames,"accuracy",entries,[])

    def test_response_parser_strict_and_age(self):
        msg={"kind":"result","id":1,"prediction":PRED}
        self.assertEqual(b.parse_result(json.dumps(msg),1),PRED)
        with self.assertRaises(b.BenchError): b.parse_result(json.dumps(msg),2)
        msg["prediction"]={**PRED,"key":"E"}
        with self.assertRaises(b.BenchError): b.parse_result(json.dumps(msg),1)

    def test_mock_end_to_end_and_stale_fail_closed(self):
        m=b.freeze(self.frames,"speed")
        result=b.run(m,self.frames,self.config(),self.root,timeout_ms=1500,min_free_mb=0)
        self.assertEqual(result["counts"]["valid"],20)
        self.assertEqual(result["counts"]["warmup"],1)
        self.assertGreater(result["cold_ms"],0)
        self.assertEqual(result["latency_ms"]["n"],20)
        self.assertGreater(result["resources"]["peak_working_set_mb"],0)
        bad=b.run(m,self.frames,self.config("wrong"),self.root,timeout_ms=1500,min_free_mb=0)
        self.assertEqual(bad["counts"]["valid"],0)
        self.assertFalse(bad["eligible_for_accuracy"])

    def test_timeout_and_memory_fail_closed(self):
        m=b.freeze(self.frames,"speed")
        result=b.run(m,self.frames,self.config("hang"),self.root,timeout_ms=200,min_free_mb=0,warmup_timeout_ms=200)
        self.assertEqual(result["counts"]["valid"],0)
        self.assertFalse(result["eligible_for_accuracy"])
        result=b.run(m,self.frames,self.config(),self.root,timeout_ms=1000,min_free_mb=0,limit_mb=1)
        self.assertFalse(result["eligible_for_accuracy"])

    def test_missing_artifact_before_spawn(self):
        c=self.config(); c["artifacts"][0]["path"]="missing.gguf"
        with self.assertRaises(b.BenchError): b.run(b.freeze(self.frames,"speed"),self.frames,c,self.root)

    def test_accuracy_gate_and_latest_frame_sequence(self):
        idx=[{"file":f"{i:02}.png","recording":"heldout","encounter":"e","t_ms":i*5,"truth":PRED} for i in range(20)]
        m=b.freeze(self.frames,"accuracy",idx,["train"])
        cfg=self.config("slow")
        with self.assertRaises(b.BenchError): b.run(m,self.frames,cfg,self.root,min_free_mb=0)
        receipt=b.run(b.freeze(self.frames,"speed"),self.frames,cfg,self.root,min_free_mb=0)
        self.assertTrue(receipt["eligible_for_accuracy"])
        result=b.run(m,self.frames,cfg,self.root,min_free_mb=0,timing="sequence",speed_receipt=receipt)
        self.assertGreater(result["counts"]["dropped"],0)
        self.assertEqual(result["counts"]["dropped"]+result["counts"]["valid"],20)
        self.assertEqual(result["accuracy"]["scene"]["total"],20)
        self.assertEqual(result["encounters"]["detected_encounters"],1)
        bad={**receipt,"identity":{}}
        with self.assertRaises(b.BenchError): b.run(m,self.frames,cfg,self.root,min_free_mb=0,speed_receipt=bad)

    def test_malformed_after_warmup_and_cli_freeze(self):
        result=b.run(b.freeze(self.frames,"speed"),self.frames,self.config("invalid_after"),self.root,min_free_mb=0)
        self.assertEqual(result["counts"]["invalid"],1)
        self.assertEqual(result["counts"]["unprocessed"],19)
        self.assertFalse(result["eligible_for_accuracy"])
        dest=self.root/"manifest.json"
        self.assertEqual(b.main(["freeze","speed",str(self.frames),str(dest)]),0)
        self.assertEqual(json.loads(dest.read_text()), b.freeze(self.frames,"speed"))

    def test_metric_denominators_include_misses_and_abstention(self):
        rows=[{"truth":PRED,"prediction":PRED,"status":"valid","recording":"r","encounter":"e","t_ms":0,"ms":50},
              {"truth":PRED,"prediction":None,"status":"timeout","recording":"r","encounter":"e","t_ms":100,"ms":None},
              {"truth":{**PRED,"threat":"absent","side":"none"},"prediction":PRED,"status":"valid","recording":"r","encounter":"f","t_ms":0,"ms":80}]
        metrics=b.accuracy(rows)
        self.assertEqual(metrics["threat"]["tp"],1)
        self.assertEqual(metrics["threat"]["fn"],1)
        self.assertEqual(metrics["threat"]["fp"],1)
        self.assertEqual(metrics["scene"]["total"],3)

    def test_store_python_alias_is_hashed_through_the_real_executable(self):
        # Python из магазина Microsoft запускается через ярлык, который нельзя открыть как файл.
        real=b.file_hash
        alias=Path(sys.executable).resolve()
        target=self.root/"real.exe"; target.write_bytes(b"real")
        other=self.root/"other.exe"; other.write_bytes(b"")
        def unreadable(path):
            if Path(path) in (alias,other.resolve()): raise OSError(22,"Invalid argument")
            return real(path)
        with patch.object(b,"file_hash",unreadable), patch.object(b.psutil.Process,"exe",return_value=str(target)):
            _,identity=b.preflight(self.config(),self.root)
            self.assertEqual(identity["executable_sha256"],real(target))
            with self.assertRaises(b.BenchError): b.preflight({**self.config(),"command":[str(other)]},self.root)


if __name__ == '__main__': unittest.main()
