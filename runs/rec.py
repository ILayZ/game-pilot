import cv2,numpy as np,sys
r,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); cols=4
base=os.environ.get('GAME_RECORDINGS','recordings')+f'/recording{r}'
import glob,os
d={os.path.basename(p):p for p in glob.glob(base+r'\**\f*.jpg',recursive=True)}
fr=[]
for i in range(a,b+1):
    p=d.get(f'f{i:05d}.jpg')
    if not p: continue
    x=cv2.resize(cv2.imread(p)[38:758,1:1153],(480,300)); x=cv2.convertScaleAbs(x,alpha=1.5,beta=10); cv2.putText(x,str(i),(8,28),0,.9,(0,255,255),2); fr.append(x)
while len(fr)%cols: fr.append(np.zeros_like(fr[0]))
cv2.imwrite('runs/m.jpg',np.vstack([np.hstack(fr[i:i+cols]) for i in range(0,len(fr),cols)]))
