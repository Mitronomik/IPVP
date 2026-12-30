"""One fixed paired panel. No online parameter updates. Floating decisions use float64."""
import hashlib
from world import *
CASES=('B','C','main','stable','scatter','dead','reverse','restore','masked')
def forecast(h,w):
    return sig(h@w[4]+w[5]).reshape(len(h),3,3)
def digest(p):
    return hashlib.sha256(p.tobytes()).hexdigest()
def act(d,w,case):
    groups,err=panel(d,case)
    feedback=panel(d,'stable')[1] if case=='masked' else err
    tmax,n=groups.shape
    rows=np.arange(n)
    h=np.zeros((n,D))
    forecasts=[];choices=[];errors=[]
    for group,e,f in zip(groups,err,feedback):
        p=forecast(h,w)[rows,group]
        a=(p+FEE).argmin(1)
        h,_=step(h,(group*3+a)*2+f[rows,a],w)
        forecasts.append(p)
        choices.append(a)
        errors.append(e[rows,a])
    p=np.array(forecasts)
    assert np.isfinite(p).all()
    # Compact view and digest for exact reconstruction from actions and weights.
    return dict(p16=p.astype('f2'),p_sha=digest(p),choice=np.array(choices,dtype='u1'),mistake=np.array(errors,dtype='u1'))
def force(d,w,case):
    groups,e=panel(d,case)
    n=len(d['start'])
    h=np.zeros((n,D))
    out=np.zeros((n,3,3))
    stop=3*(d['start'].astype(int)+8)
    for t in range(int(stop.max())):
        h,_=step(h,groups[t]*6+e[t,:,0],w)
        where=(t+1==stop)
        if where.any():out[where]=forecast(h,w)[where]
    return out
def rules(d,case):
    # Histories are indexed by visible group. Oracle uses the true latent group.
    g,e=panel(d,case)
    n=len(d['start']);rows=np.arange(n)
    oracle=np.zeros_like(g)
    cycle=np.arange(len(g))[:,None]//3
    useful=(cycle>=d['start'])&(d['order']==d['damaged'])
    if case in ('dead','stable'):useful[:]=False
    if case=='restore':useful&=cycle<24
    good=np.broadcast_to(d['good'],g.shape).copy()
    if case in ('B','C'):good[:]=1 if case=='B' else 2
    if case=='reverse':good[72:]=3-good[72:]
    oracle[useful]=good[useful]
    method=np.zeros((n,3),dtype='u1')
    history=np.zeros((n,3,6),dtype='u1')
    age=np.zeros((n,3),int)
    rule=[]
    for t,ct in enumerate(g):
        a=method[rows,ct]
        rule.append(a)
        buf=history[rows,ct]
        buf[:,:5]=buf[:,1:].copy()
        buf[:,5]=e[t,rows,a]
        age[rows,ct]+=1
        length=age[rows,ct]
        flip=((a==0)&(length>=6)&(buf.sum(1)>=3))|((a==1)&(length>=3)&(buf[:,3:].sum(1)>=2))
        method[rows,ct]+=flip
        buf[flip]=0
        history[rows,ct]=buf
        age[rows[flip],ct[flip]]=0
    return {'rule':np.array(rule),'oracle':oracle}
def run():
    d=draw(np.random.default_rng(282902),2048,40,False)
    save('exam',**d)
    save('rules',**{k+'_'+label:v for k in CASES for label,v in rules(d,k).items()})
    for s in SEEDS:
        w=weights(s)
        for k in CASES:
            z=act(d,w,k)
            save(f'run_{s}_{k}',**z)
            print(s,k,z['p_sha'],flush=True)
        save(f'force_{s}',**{k:force(d,w,k) for k in ('main','scatter')})
if __name__=='__main__':run()
