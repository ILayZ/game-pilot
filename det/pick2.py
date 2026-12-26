"""Второй отбор: кадры, где сеть подозревает Чику или Монти не вплотную, и кадры за 3-8 с до поимки."""
import json,shutil,os,collections,cv2,numpy as np
F=[json.loads(l) for l in open('det/seen.jsonl')];L={json.loads(l)['f'] for l in open('det/raw.jsonl')}
R=collections.defaultdict(list)
for f in F: R[f['run']].append(f)
A,B=[],[]
for run,fs in R.items():
    e=[json.loads(l) for l in open(f'runs/play_{run}.jsonl',encoding='utf-8')];e=[x for x in e if x['event']=='route_end']
    for f in fs:
        n=f"{run}_{f['frame']}"
        if n in L: continue
        if any(s[0]!='guard' and s[1]>=.25 and .1<s[3]<.85 for s in f['seen']): A.append((run,f['frame'],n))
        elif e and e[0].get('over') and 3.5<e[0]['t']-f['t']<8: B.append((run,f['frame'],n))
seen=[];k=[0,0]
for i,(run,fr,n) in enumerate(A+B):
    im=cv2.imread(f'runs/play_{run}/{fr}')
    if im is None: continue
    g=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(24,15)).astype(np.float32)
    if g.mean()<6: continue
    v=(g-g.mean())/(g.std()+1);late=i>=len(A)
    if late and any(np.abs(v-w).mean()<.2 for w in seen): continue
    if late and k[1]>=150: break
    seen.append(v);k[late]+=1;cv2.imwrite('det/images/'+n,im,[cv2.IMWRITE_JPEG_QUALITY,95])
print('подозрения',k[0],'перед поимкой',k[1],'из',len(B))
