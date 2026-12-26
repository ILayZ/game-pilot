"""Кадры прогона листом: python runs/show.py ПРОГОН ОТ ДО -> runs/m.jpg"""
import cv2,numpy as np,sys,os
r,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);t=[]
for i in range(a,b+1):
    p=f"runs/play_20261226_{r}/{i:03d}.jpg"
    if not os.path.exists(p): continue
    x=cv2.resize(cv2.imread(p),(400,250));cv2.putText(x,str(i),(5,22),0,.7,(0,255,255),2);t.append(x)
while len(t)%4:t.append(t[0]*0)
cv2.imwrite("runs/m.jpg",np.vstack([np.hstack(t[i:i+4]) for i in range(0,len(t),4)]))
