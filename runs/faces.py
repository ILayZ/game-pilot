"""Когда охранник замечал бота (лицо во весь экран) или Чика ловила: python runs/faces.py [С КАКОГО ЗАПУСКА]"""
import glob,json,sys,os,cv2,numpy as np
first=sys.argv[1] if len(sys.argv)>1 else ""
for f in sorted(glob.glob("runs/play_2026*.jsonl")):
    name=os.path.basename(f)[14:20]
    if name<first: continue
    fo=[r for r in map(json.loads,open(f,encoding="utf-8")) if r.get("event")=="follow" and r.get("place") is not None]
    if not fo: continue
    pics=sorted(glob.glob(f[:-6]+"/*.jpg")) or sorted(glob.glob(f[:-6]+"*/*.jpg"))
    seen=[]
    for i,p in enumerate(pics):
        x=cv2.cvtColor(cv2.resize(cv2.imread(p),(160,100)),cv2.COLOR_BGR2HSV)[5:95,30:130]
        white=((x[...,2]>215)&(x[...,1]<60)).astype(np.uint8)
        share=white.mean(); 
        n,_,st,_=cv2.connectedComponentsWithStats(white)
        if n>1 and st[1:,4].max()/white.size>.10 and share<.7:
            s=st[1:][st[1:,4].argmax()]
            r=fo[min(i,len(fo)-1)]; seen.append((i,round(r["t"]),round(r["place"]),round(s[4]/white.size,2)))
    print(name,"конец",round(max(r["place"] for r in fo)),seen)
