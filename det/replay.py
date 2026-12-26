"""Прогнать сеть по записям бота: python det/replay.py [С ДАТЫ_ВРЕМЕНИ]. Пишет det/seen.jsonl: прогон, кадр, t, враги."""
import glob,json,os,sys,time
sys.path.insert(0,'.')
import cv2,numpy as np
from bot.enemies import Detector
D=Detector('bot/games/fnaf_enemies.onnx',['chica','monty','guard']);n=0;t0=time.time()
with open('det/seen.jsonl','w',encoding='utf-8') as out:
    for f in sorted(glob.glob('runs/play_2026*.jsonl')):
        run=f[-21:-6]
        if run<(sys.argv[1] if len(sys.argv)>1 else ''): continue
        for l in open(f,encoding='utf-8'):
            r=json.loads(l)
            if not r.get('frame'): continue
            im=cv2.imread(os.path.join(f[:-6],r['frame']))
            if im is None: continue
            E=D.look(im,.25);n+=1
            out.write(json.dumps({'run':run,'frame':r['frame'],'t':r['t'],'place':r.get('place'),'seen':[[e.name,round(e.sure,2),round(e.angle,1),round(e.height,3)] for e in E]})+'\n')
print(n,'кадров,',round((time.time()-t0)/max(n,1)*1000),'мс на кадр вместе с чтением')
