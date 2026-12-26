import json,cv2,numpy as np
R=[json.loads(l) for l in open('det/raw.jsonl')];S={f"{f['run']}_{f['frame']}":f['seen'] for f in map(json.loads,open('det/seen.jsonl'))}
def cut(k,b,lab,col):
    im=cv2.convertScaleAbs(cv2.imread('det/images/'+R[k]['f']),alpha=2,beta=8);h,w=im.shape[:2];x,y,X,Y=b
    cv2.rectangle(im,(int(x*w),int(y*h)),(int(X*w),int(Y*h)),col,2);cx,cy=(x+X)/2*w,(y+Y)/2*h;s=max((X-x)*w,(Y-y)*h,80)*.75
    a,q=max(0,int(cx-s)),max(0,int(cy-s));c=cv2.resize(im[q:int(cy+s),a:int(cx+s)],(200,200));cv2.putText(c,lab,(4,18),0,.55,(0,255,255),2);return c
A,B,bad=[],[],[]
for k in range(622,len(R)):
    for j,b in enumerate(R[k]['boxes']):
        try: y,x,Y,X=[v/1000 for v in b['box_2d']];A.append(cut(k,(x,y,X,Y),f"{k}.{j} {b['name'][:2]}",(0,255,0)))
        except Exception: bad.append((k,b))
    if not R[k]['boxes']:
        im=cv2.convertScaleAbs(cv2.imread('det/images/'+R[k]['f']),alpha=2,beta=8);c=cv2.resize(im,(330,206));cv2.putText(c,str(k),(4,18),0,.55,(0,255,255),2);B.append(c)
print('рамок',len(A),'пустых',len(B),'плохих',bad)
def save(T,n,p):
    while len(T)%n: T.append(np.zeros_like(T[0]))
    cv2.imwrite(p,np.vstack([np.hstack(T[i:i+n]) for i in range(0,len(T),n)]))
save(A[:120],10,'runs/m1.jpg');save(A[120:] or A[:1],10,'runs/m2.jpg');save(B[:78],6,'runs/m3.jpg');save(B[78:] or B[:1],6,'runs/m4.jpg')
