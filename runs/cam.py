"""Снимать открытую камеру Faz-Watch: python runs/cam.py СЕК ПАПКА. Кадр 1152x720 раз в 0.5 с; в конце движение на runs/m.jpg"""
import sys,time,os,glob
sys.path.insert(0,".")
import cv2,numpy as np
from bot.game import GameWindow
from bot.games.fnaf import PROFILE
from bot.reflex import playing
w=GameWindow(PROFILE.processes,PROFILE.title);out=sys.argv[2];os.makedirs(out,exist_ok=True)
t0=time.time();n=0
while time.time()-t0<float(sys.argv[1]):
    im=w.grab();cv2.imwrite(f"{out}/{n:03d}.jpg",im);n+=1
    if (np.abs(im[4:14,200:900].reshape(-1,3).mean(0)-PROFILE.menu_bar)>25).any() and n>3:
        print("часы закрылись на",round(time.time()-t0,1));break
    time.sleep(max(0,t0+n*.5-time.time()))
F=[cv2.imread(p) for p in sorted(glob.glob(out+"/*.jpg"))]
tiles=[]
for i in range(0,len(F),max(1,len(F)//20)):
    im=cv2.convertScaleAbs(F[i][100:,:],alpha=1.7);im=cv2.resize(im,(533,287));cv2.putText(im,f"{i*.5:.0f}s",(5,20),0,.6,(0,255,255),2);tiles.append(im)
while len(tiles)%3: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite("runs/m.jpg",np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]));print(n)
