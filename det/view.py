"""Показать размеченные кадры: python det/view.py НОМЕРА_ИЛИ_ЧАСТЬ(pos|neg) С СКОЛЬКО -> runs/m.jpg. Номер = строка raw.jsonl"""
import json,sys,cv2,numpy as np
R=[json.loads(l) for l in open('det/raw.jsonl',encoding='utf-8')];kind,a,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);T=[]
I=[k for k,r in enumerate(R) if bool(r['boxes'])==(kind=='pos')]
for k in I[a:a+n]:
    r=R[k];im=cv2.imread('det/images/'+r['f']);h,w=im.shape[:2];im=cv2.convertScaleAbs(im,alpha=1.5);im=cv2.resize(im,(400,250))
    for j,b in enumerate(r['boxes']):
        try: y,x,Y,X=[v/1000 for v in b['box_2d']]
        except Exception: continue
        c={'chica':(255,120,255),'monty':(0,255,0),'guard':(255,255,0),'dj':(0,140,255)}.get(b['name'],(255,255,255))
        cv2.rectangle(im,(int(x*400),int(y*250)),(int(X*400),int(Y*250)),c,2);cv2.putText(im,f"{b['name'][0]}{j}",(int(x*400)+2,int(Y*250)-4),0,.5,c,1)
    cv2.putText(im,str(k),(5,18),0,.6,(0,255,255),2);T.append(im)
while len(T)%5: T.append(np.zeros_like(T[0]))
cv2.imwrite('runs/m.jpg',np.vstack([np.hstack(T[i:i+5]) for i in range(0,len(T),5)]));print(kind,len(I))
