"""Когда бот проходил узлы и чем кончил, по всем запускам: python runs/depart.py УЗЕЛ [УЗЕЛ ...]"""
import glob,json,sys,os
marks=[int(a) for a in sys.argv[1:]] or [82,110,150,250]
for f in sorted(glob.glob("runs/play_2026*.jsonl")):
    rows=[json.loads(l) for l in open(f,encoding="utf-8")]
    fo=[r for r in rows if r.get("event")=="follow" and r.get("place") is not None]
    if not fo or fo[0]["place"]>20: continue
    end=max(r["place"] for r in fo)
    if end<marks[0]: continue
    print(os.path.basename(f)[14:20],*[f"{m}:{next((round(r['t'],1) for r in fo if r['place']>=m),'-')}" for m in marks],"дошёл",round(end))
