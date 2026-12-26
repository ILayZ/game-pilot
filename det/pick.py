"""Отобрать разные кадры из runs/play_* в det/images (имя: прогон_кадр.jpg)."""
import glob,json,os,random,sys
sys.path.insert(0,'.')
import cv2,numpy as np
from bot.reflex import playing
random.seed(1);seen=[];n=0
for f in sorted(glob.glob('runs/play_2026*.jsonl')):
    d=f[:-6];ps=sorted(glob.glob(d+'/*.jpg'));run=d[-15:]
    if len(ps)<25: continue
    over='"over": true' in open(f,encoding='utf-8').read()
    tail=ps[-22:-2] if over else []
    cand=random.sample(tail,min(8,len(tail)))+random.sample(ps[5:-3],4);took=0
    for p in cand:
        im=cv2.imread(p)
        if im is None: continue
        g=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(24,15)).astype(np.float32)
        s=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,1].mean()
        if g.mean()<6 or s<25 or not playing(cv2.resize(im,(1152,720))): continue        # чёрное, помехи
        v=(g-g.mean())/(g.std()+1)
        if any(np.abs(v-w).mean()<.22 for w in seen): continue
        seen.append(v);cv2.imwrite(f"det/images/{run}_{os.path.basename(p)}",im,[cv2.IMWRITE_JPEG_QUALITY,95]);n+=1;took+=1
        if took>=6: break
print(n,im.shape)
