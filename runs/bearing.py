import cv2,numpy as np,sys
sys.path.insert(0,".")
from bot.route import *
from bot.games.fnaf import PROFILE
M=Matcher(PROFILE.fov,PROFILE.overlay,PROFILE.messages, PROFILE.hint);R=Route("routes/west_arcade",M)
K=np.array([[M.focal,0,SIZE[0]/2],[0,M.focal,SIZE[1]/2],[0,0,1]])
def bearing(now,node):
    """где стоял узел относительно нас: градусы вправо от нашего взгляда"""
    (p,d),(q,e)=now,node
    if d is None or e is None or len(d)<8 or len(e)<8: return None
    pairs=[m[0] for m in M.match.knnMatch(e,d,k=2) if len(m)==2 and m[0].distance<.75*m[1].distance]
    if len(pairs)<15: return None
    a=q[[m.queryIdx for m in pairs]];b=p[[m.trainIdx for m in pairs]]
    E,mask=cv2.findEssentialMat(a,b,K,method=cv2.RANSAC,prob=.999,threshold=1.0)
    if E is None or E.shape!=(3,3): return None
    n,Rr,t,mk=cv2.recoverPose(E,a,b,K,mask=mask)   # x_now = R x_node + t : t = центр узла в наших осях
    par=float(np.median(np.linalg.norm(a-b,axis=1)))
    return n,round(float(np.degrees(np.arctan2(t[0,0],t[2,0])))),round(float(t[1,0]),2),round(par,1)
if __name__=="__main__":
    print("узлы сами с собой, цель +5")
    for i in list(range(86,136,4))+list(range(480,535,5)): print(i,R.nodes[i].heading,bearing(R.nodes[i].features,R.nodes[i+5].features),end=" | ")
    for run,ids in (("033031",range(19,29)),("032723",range(18,33)),("032005",range(14,20))):
        import json
        P=[json.loads(l) for l in open(f"runs/play_20261226_{run}.jsonl",encoding="utf-8") if '"follow"' in l]
        print("\n==",run)
        for i in ids:
            g=small(cv2.imread(f"runs/play_20261226_{run}/{i:03d}.jpg")); pl=int(P[i]["place"]);f=M.features(g)
            print(i,pl,[ (k,bearing(f,R.nodes[pl+k].features)) for k in (3,5,8)])
