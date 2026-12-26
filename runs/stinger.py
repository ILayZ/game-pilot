"""Где в записях звучит сигнал «заметили» и когда бота поймали. Образец: прогон 093158, около 296 с."""
import glob,json,os,numpy as np
from scipy.signal import spectrogram,find_peaks
def spec(x): return np.log10(spectrogram(x/32768,16000,nperseg=1024,noverlap=512)[2][20:400]+1e-10)
def runs():
    for f in sorted(glob.glob('runs/play_20261226_*.jsonl')):
        log=[json.loads(l) for l in open(f,encoding='utf-8')];fr={r['frame']:r['t'] for r in log if r.get('frame')}
        d=f[:-6];ps=[p for p in glob.glob(d+'/*.jpg') if os.path.basename(p) in fr]
        if ps: 
            e=[r for r in log if r['event']=='route_end']
            yield d[-6:],np.median([os.path.getmtime(p)-fr[os.path.basename(p)] for p in ps]),(e[0]['t'] if e else fr[max(fr)]),bool(e and e[0].get('over'))
R=list(runs());files=sorted(glob.glob('runs/sound_*.npz'));n=22
T=None
for f in files:
    z=np.load(f);ck=z['clock']
    z0=next(r[1] for r in R if r[0]=='093158')
    if ck[0,0]<z0+296<ck[-1,0]:
        L=spec(z['x']);c=int(np.interp(z0+296,ck[:,0],ck[:,1])/512);w=L[:,c-62:c+62].mean(0);on=c-62+int(np.argmax(np.diff(w)));T=L[:,on:on+n]
        T=T-T.mean();T/=np.linalg.norm(T)
for f in files:
    z=np.load(f);ck=z['clock']
    if len(z['x'])<16000*60: continue
    L=spec(z['x']);sc=np.zeros(L.shape[1])
    for i in range(L.shape[1]-n):
        W=L[:,i:i+n];W=W-W.mean();q=np.linalg.norm(W);sc[i]=(W*T).sum()/q if q>1 else 0
    pk,h=find_peaks(sc,distance=60,height=.6)
    for name,z0,e,over in R:
        if z0+e<ck[0,0] or z0>ck[-1,0]: continue
        s=[(round(np.interp(i*512,ck[:,1],ck[:,0])-z0,1),round(sc[i],2)) for i in pk if 0<np.interp(i*512,ck[:,1],ck[:,0])-z0<e+1]
        print(name,'конец',round(e,1),'проигрыш' if over else '',s)
