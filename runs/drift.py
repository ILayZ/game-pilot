"""Снос вбок на сохранённых кадрах прогонов: python runs/drift.py ПРОГОН..."""
import cv2,sys,json,time
sys.path.insert(0,".")
from bot.route import *
from bot.games.fnaf import PROFILE
t=time.time();R=Route("routes/west_arcade",Matcher(PROFILE.fov,PROFILE.overlay,PROFILE.messages, PROFILE.hint));print("загрузка",round(time.time()-t,1),"узлов со стороной",sum(n.side is not None for n in R.nodes))
for run in sys.argv[1:]:
    P=[json.loads(l) for l in open(f"runs/play_20261226_{run}.jsonl",encoding="utf-8") if '"follow"' in l];print("==",run)
    for i,o in enumerate(P):
        x=cv2.imread(f"runs/play_20261226_{run}/{i:03d}.jpg")
        if x is None: continue
        t=time.time();f=R.locate(small(x),o["place"]);a=time.time()
        if f: d=R.drift(f.node);print(i,f.node,"снос",None if d is None else round(d-f.error),"ош",round(f.error),f"{a-t:.3f}+{time.time()-a:.3f}",end=" | ")
    print()
