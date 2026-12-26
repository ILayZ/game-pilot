"""Что сеть видит в кадрах с открытыми часами (вкладка с камерой)."""
import glob,os,sys;sys.path.insert(0,'.')
import cv2,numpy as np
from bot.enemies import Detector
from bot.games.fnaf import PROFILE
N=['chica','monty','guard'];D={k:Detector(f'det/cmp/{k}.onnx',N) for k in ('now','best')};T=[];n=0;W=0
import time
from concurrent.futures import ThreadPoolExecutor
def bar(p):
    im=cv2.imread(p,cv2.IMREAD_REDUCED_COLOR_8)          # шапка часов видна и на копии 1/8
    if im is None: return False
    y=5 if im.shape[0]>92 else 1
    return np.abs(im[y:y+2,30:110].reshape(-1,3).mean(0)-np.array(PROFILE.menu_bar)).max()<=20
t0=time.time();Q=[p for d in glob.glob(os.environ.get('GAME_RECORDINGS','recordings')+'/recording*') for p in sorted(glob.glob(d+'/*.jpg'))]
with ThreadPoolExecutor(3) as ex: P=[p for p,ok in zip(Q,ex.map(bar,Q)) if ok]
print('записей',len(Q),'похоже на часы',len(P),round(time.time()-t0),'с',flush=True);P=P[::max(1,len(P)//150)]
for p in P:
    im=cv2.imread(p)
    if im is None: continue
    if im.shape[:2]!=(720,1152): im=im[38:758,1:1153] if im.shape[0]>=758 and im.shape[1]>=1153 else cv2.resize(im,(1152,720))
    if np.abs(im[4:14,200:900].reshape(-1,3).mean(0)-np.array(PROFILE.menu_bar)).max()>14: continue
    W+=1;v=im[110:700]
    if cv2.Laplacian(cv2.cvtColor(v,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var()>3500: continue        # помехи
    n+=1;s={k:[e for e in d.look(im,.25)] for k,d in D.items()}
    T.append((p,im,s))
print('кадров с часами',W,'без помех',n,{k:sum(bool(t[2][k]) for t in T) for k in D})
S=[t for t in T if any(t[2].values())];S=(S[::max(1,len(S)//8)][:8]+[t for t in T if not any(t[2].values())][::max(1,(n-len(S))//8)][:8]);O=[]
for p,im,s in S:
    im=cv2.convertScaleAbs(im,alpha=1.5)
    for k,c in (('now',(0,255,255)),('best',(0,255,0))):
        for e in s[k]: x,y,X,Y=e.box;cv2.rectangle(im,(int(x*1152),int(y*720)),(int(X*1152),int(Y*720)),c,3);cv2.putText(im,f'{e.name} {e.sure:.2f}',(int(x*1152),int(y*720)-6),0,.9,c,2)
    im=cv2.resize(im,(480,300));cv2.putText(im,p[-28:],(5,290),0,.45,(255,255,255),1);O.append(im)
while len(O)%4 or not O: O.append(np.zeros((300,480,3),np.uint8))
cv2.imwrite('runs/m1.jpg',np.vstack([np.hstack(O[i:i+4]) for i in range(0,len(O),4)]))
