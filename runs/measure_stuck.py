"""Замер: насколько меняется кадр за 0,3 с у стены и при ходьбе. Игра на паузе до и после."""
import sys,time; sys.path.insert(0,".")
import cv2,numpy as np
from drive import Drive
d=Drive(10.75); d.focus(); d.run("esc:0.08 wait:0.35")
def grabs(sec,walk):
    out=[]
    if walk: d.key("w",True)
    try:
        time.sleep(.4); end=time.monotonic()+sec
        while time.monotonic()<end:
            d.check(); out.append(cv2.cvtColor(d.window.grab(),cv2.COLOR_BGR2GRAY)); time.sleep(.28)
    finally:
        if walk: d.key("w",False)
    return out
wall=grabs(6,True); d.run("s:0.6 turn:180 wait:0.2"); walk=grabs(3.5,True)
d.run("esc:0.08")
def rows(name,f):
    for a,b in zip(f,f[1:]):
        x,y=[cv2.resize(i,(64,40)).astype(np.float32) for i in (a,b)]
        n=lambda i:(i-i.mean())/(i.std()+1e-3)
        A,B=[cv2.resize(i,(288,180)).astype(np.float32) for i in (a,b)]
        (sx,sy),r=cv2.phaseCorrelate(A[:,:],B[:,:],cv2.createHanningWindow((288,180),cv2.CV_32F))
        print(name,"diff",round(float(abs(x-y).mean()),2),"norm",round(float(abs(n(x)-n(y)).mean()),3),"corr",round(float((n(x)*n(y)).mean()),3),"shift",round(sx,1),round(sy,1),"resp",round(r,2))
rows("WALL",wall); rows("WALK",walk)
cv2.imencode(".jpg",np.hstack([cv2.resize(i,(576,360)) for i in (wall[-1],walk[0],walk[-1])]))[1].tofile("runs/sheet.jpg")
