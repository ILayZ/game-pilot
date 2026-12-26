"""Узлы, где записанный поворот не сходится с картинками: python runs/turns.py [МАРШРУТ]"""
import sys
sys.path.insert(0,".")
from bot.route import *
from bot.games.fnaf import PROFILE as P
M=Matcher(P.fov,P.overlay,P.messages, P.hint);R=Route(sys.argv[1] if len(sys.argv)>1 else "routes/west_arcade",M).nodes
for i in range(len(R)-1):
    c=M.compare(R[i+1].features,R[i].features); d=R[i+1].heading-R[i].heading
    if c and c[0]>=12 and abs(-c[1]-d)>6: print(i+1,"записан",round(d),"на вид",round(-c[1]),"точек",c[0])
    if not c and abs(d)>30: print(i+1,"крутой",round(d),"не проверить")
