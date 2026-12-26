"""Где в прогонах видна подсказка узлов с нажатием: python runs/prompts.py ПРОГОН..."""
import sys,glob,cv2,numpy as np
sys.path.insert(0,".")
from bot.route import *
from bot.games.fnaf import PROFILE as P
import json
M=Matcher(P.fov,P.overlay,P.messages,P.hint);F="routes/west_arcade"
N=json.load(open(F+"/route.json"));T=[(i,cv2.imread(f"{F}/{i:04d}.jpg",0)) for i,n in enumerate(N) if n["tap"]]
print("на показе:",[(i,M.prompts(t)) for i,t in T],"ложно на узлах:",[j for j in range(len(N)) if any(M.prompted(cv2.imread(f"{F}/{j:04d}.jpg",0),t) for _,t in T)])
for r in sys.argv[1:]:
    for f in sorted(glob.glob(f"runs/play_20261226_{r}/*.jpg")):
        g=small(cv2.imread(f))
        for i,t in T:
            if M.prompted(g,t): print(r,f[-7:-4],"узел",i)
