"""det/raw.jsonl + det/fix.json -> набор YOLO в det/set. Проверочная часть: целые прогоны, а не соседние кадры."""
import json,os,shutil,collections,zlib
NAMES=['chica','monty','guard'];fix=json.load(open('det/fix.json',encoding='utf-8'))
shutil.rmtree('det/set',ignore_errors=True)
for a in ('images','labels'):
    for b in ('train','val'): os.makedirs(f'det/set/{a}/{b}')
T=[];C=collections.Counter();seen=set()
for l in open('det/raw.jsonl',encoding='utf-8'):
    r=json.loads(l);f=r['f'];B=fix.get(f,r['boxes'])
    if B is None or f in seen: continue
    seen.add(f);part='val' if zlib.crc32(f[:15].encode())%5==0 else 'train';out=[]
    for b in B:
        v=b.get('box_2d')
        if b.get('name') not in NAMES or not v or len(v)!=4: continue
        y,x,Y,X=[min(1000,max(0,q))/1000 for q in v]
        if X-x<.004 or Y-y<.004: continue
        out.append(f"{NAMES.index(b['name'])} {(x+X)/2:.5f} {(y+Y)/2:.5f} {X-x:.5f} {Y-y:.5f}");C[part,b['name']]+=1
    shutil.copy('det/images/'+f,f'det/set/images/{part}/{f}');open(f'det/set/labels/{part}/{f[:-4]}.txt','w').write('\n'.join(out));C[part,'кадров']+=1
    if part=='train': T+=[os.path.abspath(f'det/set/images/train/{f}').replace('\\','/')]*(3 if any(o[0] in '01' for o in out) else 1)      # Чика и Монти редкие: показываем чаще
open('det/set/train.txt','w',encoding='utf-8').write('\n'.join(T))
open('det/set.yaml','w',encoding='utf-8').write('path: '+os.path.abspath('det/set').replace('\\','/')+'\ntrain: train.txt\nval: images/val\nnames: {0: chica, 1: monty, 2: guard}\n')
print(dict(C))
