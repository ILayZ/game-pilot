"""Узлы маршрута и журналы прогонов рядом: python runs/route_log.py ОТ ДО ПРОГОН..."""
import json,cv2,numpy as np,sys
sys.path.insert(0,".")
a,b=int(sys.argv[1]),int(sys.argv[2])
from bot.route import Route,Matcher
from bot.games.fnaf import PROFILE
r=Route("routes/west_arcade",Matcher(PROFILE.fov,PROFILE.overlay,PROFILE.messages, PROFILE.hint))
for i,x in enumerate(r.nodes[a:b],a): print(i,x.heading,"".join(sorted(k[0] for k in x.hold)),len(x.features[0]),x.tap or "",end=" | ")
print()
for run in sys.argv[3:]:
    print(run)
    for l in open(f"runs/play_20261226_{run}.jsonl",encoding="utf-8"):
        o=json.loads(l)
        if o["event"]=="follow" and a-3<=o["place"]<=b: print(o["t"],o["place"],o.get("search"),o["points"],o["error"],o["heading"],o["hold"])
ims=[cv2.cvtColor(cv2.resize(n.image,(320,200)),8) for n in r.nodes[a:b]]
for i,m in enumerate(ims,a): cv2.putText(m,str(i),(5,25),0,.8,(0,255,255),2)
while len(ims)%5: ims.append(ims[-1]*0)
cv2.imwrite("runs/m.jpg",np.vstack([np.hstack(ims[j:j+5]) for j in range(0,len(ims),5)]))
