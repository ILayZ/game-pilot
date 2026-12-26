"""Сравнить сети так, как их видит бот: python det/compare.py A.onnx B.onnx ... (проверочные кадры, рамка верна при перекрытии от 0.4)"""
import glob,sys
sys.path.insert(0,'.')
import cv2
from bot.enemies import Detector
N=['chica','monty','guard']
def iou(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]);h=min(a[3],b[3])-max(a[1],b[1])
    if w<=0 or h<=0: return 0
    return w*h/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h)
F=[]
for p in sorted(glob.glob('det/set/images/val/*.jpg')):
    T=[]
    for l in open(p.replace('images','labels')[:-4]+'.txt'):
        if l.strip(): k,x,y,w,h=map(float,l.split());T.append((N[int(k)],(x-w/2,y-h/2,x+w/2,y+h/2)))
    F.append((cv2.imread(p),T))
for m in sys.argv[1:]:
    d=Detector(m,N);S=[(d.look(im,.25),T) for im,T in F]
    for sure in (.4,.65):
        hit={n:0 for n in N};all_={n:0 for n in N};false={n:0 for n in N};far=[0,0]
        for E,T in S:
            left=list(T)
            for n,b in T: all_[n]+=1
            for e in sorted((e for e in E if e.sure>=sure),key=lambda e:-e.sure):
                j=max(range(len(left)),key=lambda i:iou(e.box,left[i][1]) if left[i][0]==e.name else 0,default=None)
                if j is not None and left[j][0]==e.name and iou(e.box,left[j][1])>=.4: hit[e.name]+=1;left.pop(j)
                else: false[e.name]+=1
        print(m.split('/')[-1],'порог',sure,'|',' '.join(f'{n}: найдено {hit[n]}/{all_[n]}, ложных {false[n]};' for n in N))
