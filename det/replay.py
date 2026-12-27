"""Прогнать сеть по записям бота: python det/replay.py [С ДАТЫ_ВРЕМЕНИ]. Пишет det/seen.jsonl: прогон, кадр, t, враги."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,'.')
from det.play_runs import records, selected
runs = selected()
import cv2
from bot.enemies import Detector
D=Detector('bot/games/fnaf_enemies.onnx',['chica','monty','guard']);n=0;t0=time.time()
with open('det/seen.jsonl','w',encoding='utf-8') as out:
    for run, log in runs:
        seen = set()
        for r in records(log):
            frame = r.get("frame")
            if not isinstance(frame, str) or not frame or Path(frame).name != frame:
                continue
            if not isinstance(r.get("t"), (int, float)) or frame in seen:
                continue
            seen.add(frame)
            im = cv2.imread(str(log.with_suffix("") / frame))
            if im is None: continue
            E=D.look(im,.25);n+=1
            out.write(json.dumps({'run':run,'frame':r['frame'],'t':r['t'],'place':r.get('place'),'seen':[[e.name,round(e.sure,2),round(e.angle,1),round(e.height,3)] for e in E]})+'\n')
print(n,'кадров,',round((time.time()-t0)/max(n,1)*1000),'мс на кадр вместе с чтением')
