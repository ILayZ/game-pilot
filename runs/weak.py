"""Как узнаются кадры ПРОГОНА от A до B среди узлов C..D: python runs/weak.py ПРОГОН A B C D [clip]"""
import sys,cv2,numpy as np
sys.path.insert(0,".")
from bot.route import *
from bot.games.fnaf import PROFILE as P
r,a,b,c,d=sys.argv[1],*map(int,sys.argv[2:6])
M=Matcher(P.fov,P.overlay,P.messages,P.hint)
if len(sys.argv)>6: M.sift=cv2.SIFT_create(800,contrastThreshold=float(sys.argv[6]))
N=[(i,M.features(cv2.imread(f"routes/west_arcade/{i:04d}.jpg",0))) for i in range(c,d+1)]
for f in range(a,b+1):
    n=M.features(small(cv2.imread(f"runs/play_20261226_{r}/{f:03d}.jpg")))
    x=sorted([(M.compare(n,q) or (0,0,0))+(i,) for i,q in N],reverse=True)[:3]
    print(f,len(n[0]),[(i,p,round(e),round(s,2)) for p,e,s,i in x])
