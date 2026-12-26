"""Лист кадров последнего запуска бота -> runs/sheet.jpg"""
import cv2,numpy as np
from pathlib import Path
d=sorted(Path("runs").glob("play_*/"))[-1]; ims=[]; print(d)
for f in sorted(d.glob("*.jpg")):
    im=cv2.convertScaleAbs(cv2.resize(cv2.imdecode(np.fromfile(f,np.uint8),1),(400,250)),alpha=1.5,beta=10)
    cv2.putText(im,f.stem,(8,24),0,.7,(255,255,255),2); ims.append(im)
while len(ims)%4: ims.append(np.zeros_like(ims[0]))
cv2.imencode(".jpg",np.vstack([np.hstack(ims[i:i+4]) for i in range(0,len(ims),4)]))[1].tofile("runs/sheet.jpg")
