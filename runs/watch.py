"""Разведка Faz-Watch мышью (часы открыты): python runs/watch.py "click:X,Y drag:X,Y,X2,Y2 wheel:N shot" в точках окна 1152x720 -> runs/m.jpg"""
import sys,time,ctypes
sys.path.insert(0,".")
import cv2,numpy as np
from bot.game import GameWindow
from bot.games.fnaf import PROFILE
from drive import Drive
import reload as R
w=GameWindow(PROFILE.processes,PROFILE.title);d=Drive(PROFILE.counts_per_degree,w);d.focus();out=[]
for s in sys.argv[1].split():
    name,_,a=s.partition(":");a=[float(v) for v in a.split(",") if v]
    d.check()
    if name=="click": R.click(d,int(a[0]),int(a[1]));time.sleep(.5)
    elif name=="drag":
        R.hover(d,int(a[0]),int(a[1]));d.mouse(flags=2);time.sleep(.1)
        for k in range(20): d.mouse(int((a[2]-a[0])/20),int((a[3]-a[1])/20));time.sleep(.02)
        d.mouse(flags=4);time.sleep(.4)
    elif name=="wait": time.sleep(a[0])
    elif name=="tab" or name=="esc": d.run(name+":0.08 wait:0.5")
    elif name=="open":
        for _ in range(4):
            if (np.abs(w.grab()[4:14,200:900].reshape(-1,3).mean(0)-PROFILE.menu_bar)<25).all(): break
            d.run("tab:0.1 wait:0.7")
    elif name=="shot": out.append(cv2.resize(w.grab(),(800,500)))
if out:
    while len(out)%2: out.append(np.zeros_like(out[0]))
    cv2.imwrite("runs/m.jpg",np.vstack([np.hstack(out[i:i+2]) for i in range(0,len(out),2)]))
