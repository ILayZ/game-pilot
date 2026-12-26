import glob,json,sys;sys.path.insert(0,'.')
import cv2,numpy as np
from bot.enemies import Detector,chaser
N=['chica','monty','guard'];D={k:Detector(f'det/cmp/{k}.onnx',N) for k in ('now','best','b')};tiles=[]
for r in ('113840','114036','114220','114413'):
    n=0;C={k:[0,0] for k in D}
    for p in sorted(glob.glob(f'runs/play_20261226_{r}/*.jpg')):
        im=cv2.imread(p);n+=1;s={}
        for k,d in D.items():
            E=d.look(im,.4);s[k]=[e for e in E if e.name!='guard' and e.sure>=.65];C[k][0]+=bool(s[k]);C[k][1]+=chaser(E,('chica','monty')) is not None
        if len({bool(v) for v in s.values()})>1 or any(e.height<.75 for v in s.values() for e in v):
            t=cv2.convertScaleAbs(im,alpha=1.7);h,w=t.shape[:2]
            for k,c in (('now',(0,255,255)),('best',(0,255,0)),('b',(255,0,255))):
                for e in s[k]: x,y,X,Y=e.box;cv2.rectangle(t,(int(x*w),int(y*h)),(int(X*w),int(Y*h)),c,4 if k=='now' else 2)
            t=cv2.resize(t,(480,300));cv2.putText(t,f"{r}/{p[-7:-4]} now{len(s['now'])} best{len(s['best'])} b{len(s['b'])}",(6,22),0,.6,(255,255,255),2);tiles.append(t)
    print(r,'кадров',n,{k:f'с врагом {a}, повод бежать {b}' for k,(a,b) in C.items()})
print('спорных',len(tiles));tiles=tiles[:12]
while len(tiles)%3 or not tiles: tiles.append(np.zeros((300,480,3),np.uint8))
cv2.imwrite('runs/m1.jpg',np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]))
