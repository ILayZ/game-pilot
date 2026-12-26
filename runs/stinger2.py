import sys;sys.argv=['x'];src=open('runs/stinger.py',encoding='utf-8').read().split("T=None")[0];exec(src)
# превышение над фоном предыдущей секунды, усреднённое по 0.4 с, только тональные линии (минус соседние частоты)
def tones(L):
    k=12;c=np.cumsum(np.pad(L,((0,0),(1,0))),1);m=(c[:,k:]-c[:,:-k])/k          # m[:,i]: среднее кадров i..i+k
    d=m[:,40:]-m[:,:-40]                                                      # сейчас минус 1.3 с назад
    s=np.cumsum(np.pad(d,((8,8),(0,0)),mode='edge'),0);loc=(s[15:]-np.pad(s,((1,0),(0,0)))[:-16])/16
    return d[:loc.shape[0]]-loc[:d.shape[0]]
z0={r[0]:r for r in R};D={}
for f in files:
    z=np.load(f)
    if len(z['x'])<16000*60: continue
    D[f]=(tones(spec(z['x'])),z['clock'])
def pick(run,t,w=2.5):
    for f,(d,ck) in D.items():
        w0=z0[run][1]+t
        if ck[0,0]<w0-w and w0+w<ck[-1,0]:
            a,b=[int(np.interp(w0+s,ck[:,0],ck[:,1])/512)-40 for s in (-w,w)]
            e=(np.clip(d[:,a:b],0,None)**2).sum(0);i=a+int(e.argmax());return d[:,i]
V=[(r,t,pick(r,t)) for r,t in (('093158',296),('093158',210),('093736',160),('093736',170),('093736',172.5))]
U=np.array([v/np.linalg.norm(v) for _,_,v in V]);print(np.round(U@U.T,2))
for (r,t,v) in V: print(r,t,'тоны, Гц',sorted(int((i+20)*15.625) for i in np.argsort(v)[-10:]))
T=U[[2,3,4]].mean(0);T/=np.linalg.norm(T)
for f,(d,ck) in D.items():
    s=(T@d)/np.maximum(np.linalg.norm(d,axis=0),4);pk,_=find_peaks(s,distance=60,height=.45)
    for name,zz,e,over in R:
        if zz+e<ck[0,0] or zz>ck[-1,0]: continue
        print(name,'конец',round(e,1),'проигрыш' if over else '',[(round(x,1),round(s[i],2)) for i in pk if 0<(x:=np.interp((i+40)*512,ck[:,1],ck[:,0])-zz)<e+1])
np.save('runs/stinger.npy',T)
