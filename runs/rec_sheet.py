"""Лист кадров записи: python runs/rec_sheet.py 1 660 815 [шаг]"""
import os
import sys, cv2, numpy as np
from pathlib import Path
R=Path(os.environ.get('GAME_RECORDINGS','recordings'))
rec,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); step=int(sys.argv[4]) if len(sys.argv)>4 else 1
t=[]
for n in range(a,b,step):
    f=R/f"recording{rec}/f{n:05d}.jpg"
    if not f.exists(): continue
    im=cv2.resize(cv2.imdecode(np.fromfile(f,np.uint8),1)[38:758,1:1153],(288,180)); im=cv2.convertScaleAbs(im,alpha=1.5,beta=10)
    cv2.putText(im,str(n),(3,16),0,.5,(255,255,255),2); t.append(im)
while len(t)%7:t.append(np.zeros_like(t[0]))
cv2.imencode(".jpg",np.vstack([np.hstack(t[i:i+7]) for i in range(0,len(t),7)]))[1].tofile("runs/sheet.jpg"); print(len(t))
