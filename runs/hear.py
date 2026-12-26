"""Спектр звука рядом с прогоном: python runs/hear.py ЗВУК ПРОГОН ... -> runs/m.jpg. Время по оси совпадает с t в журнале."""
import sys,glob,os,json,cv2,numpy as np
from scipy.signal import spectrogram
z=np.load(sys.argv[1]);x=z["x"]/32768;clock=z["clock"]
rows=[]
for run in sys.argv[2:]:
    pics=sorted(glob.glob(f"runs/play_20261226_{run}/*.jpg"))
    log=[json.loads(l) for l in open(f"runs/play_20261226_{run}.jsonl",encoding="utf-8")]
    fr={r["frame"]:r["t"] for r in log if r.get("frame")}
    zero=np.median([os.path.getmtime(p)-fr[os.path.basename(p)] for p in pics if os.path.basename(p) in fr])
    end=next(r["t"] for r in log if r["event"]=="route_end")
    at=lambda t:int(np.interp(zero+t,clock[:,0],clock[:,1]))
    a=max(0,(clock[0,0]-zero));part=x[at(a):at(end)]
    f,t,s=spectrogram(part,16000,nperseg=1024,noverlap=512)
    img=10*np.log10(s[:384]+1e-10);img=np.clip((img+95)/65*255,0,255).astype(np.uint8)[::-1]
    img=cv2.applyColorMap(cv2.resize(img,(2000,384)),cv2.COLORMAP_INFERNO)
    for q in range(int(a)//10*10+10,int(end),10):
        X=int((q-a)/(end-a)*2000);cv2.line(img,(X,370),(X,384),(255,255,255),1);cv2.putText(img,str(q),(X+2,382),0,.4,(255,255,255),1)
    cv2.putText(img,run,(5,20),0,.6,(0,255,0),2);rows.append(img)
    print(run,"запись с t=",round(a,1),"конец",end)
cv2.imwrite("runs/m.jpg",np.vstack(rows))
