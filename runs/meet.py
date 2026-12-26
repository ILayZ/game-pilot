"""Где конец ПОКАЗА сходится с МАРШРУТОМ: python runs/meet.py ПОКАЗ МАРШРУТ ОКОЛО [СКОЛЬКО]"""
import sys,json,cv2
sys.path.insert(0,".")
from bot.route import *
from bot.games.fnaf import PROFILE as P
part,full,near=sys.argv[1],sys.argv[2],int(sys.argv[3]);k=int(sys.argv[4]) if len(sys.argv)>4 else 8
R=Route(full,Matcher(P.fov,P.overlay,P.messages, P.hint));N=json.load(open(part+"/route.json"))
for i in range(len(N)-k,len(N)):
    f=R.locate(cv2.imread(f"{part}/{i:04d}.jpg",0),near,40,60)
    print(i,round(N[i]["heading"]),f and (f.node,"курс там",round(R.nodes[f.node].heading),"точек",f.points,"ошибка",round(f.error),"масштаб",round(f.scale,2),"сдвиг курса",round(R.nodes[f.node].heading-f.error-N[i]["heading"])))
