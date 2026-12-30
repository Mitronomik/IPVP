from model import *
import platform,sys
def env(g,n):
    typ=g.integers(8,size=n)
    start=np.where(typ<2,49,g.integers(4,29,n))
    end=np.where(typ>=5,start+g.integers(4,17,n)-1,48)
    return start,end
def book(name,w,initial,curve):
    assert np.isfinite(curve).all() and all(np.isfinite(p).all() for p in w)
    save(name,curve=curve,**{f'initial{k}':a for k,a in enumerate(initial)},
        **{f'final{k}':a for k,a in enumerate(w)})
def fit(s):
    n=16384
    g=gen(s,0)
    w=init(g,False);initial=[u.copy() for u in w]
    lo,hi=env(g,n)
    at=np.sort(np.argsort(g.random((n,48)),axis=1)[:,:12],axis=1)+1
    good=g.random((n,12))<np.where((at>=lo[:,None])&(at<=hi[:,None]),.70,.03)
    a=g.binomial(64,.2,(n,12))
    b=g.binomial(64,np.where(good,.03,.37))
    save(f'sparse{s}',lo=lo.astype('u1'),hi=hi.astype('u1'),at=at.astype('u1'),
         good=good,a=a.astype('u1'),b=b.astype('u1'))
    times=np.zeros((n,4));signal=times.copy()
    rows=[]
    for k in range(12):
        rows.append(encode(at[:,k],times,signal))
        times,signal=append(times,signal,at[:,k],a[:,k]-b[:,k])
    x=np.stack(rows,1).reshape(-1,13);y=(a>b).ravel().astype(float)
    m=[u*0 for u in w];v=[u*0 for u in w];curve=[]
    for epoch in range(6):
        order=g.permutation(len(y))
        for i in order.reshape(-1,256):
            loss,gr=bce(x[i],w,y[i])
            norm=step(w,m,v,gr,len(curve)+1)
            curve.append([loss,norm])
        print(s,'prediction',epoch,np.mean(curve[-768:],0),flush=True)
    book(f'predict{s}',w,initial,curve)
    return w
N=128
def batch(g,w,pred,end):
    lo,hi=env(g,N)
    times=np.zeros((N,4));signal=times.copy();t=np.zeros(N,int)
    states=[];dec=[];reward=[]
    log=np.zeros((N,12,10),dtype='u2')
    for k in range(12):
        active=t<48
        x=inputs(np.minimum(t,48),k,times,signal,pred)
        p=policy(x,w)[2]
        action=(g.random((N,1))>=p.cumsum(1)).sum(1)
        states.append(x);dec.append(action)
        t=t+DELAY[action]
        valid=t<=48
        good=g.random(N)<np.where((t>=lo)&(t<=hi),.70,.03)
        q=g.integers(0,2,N)
        h=g.binomial(48,.2,N);a=g.binomial(64,.2,N)
        risk=np.where(good,.03,.37)
        b=g.binomial(64,risk)
        choice=terminal(q,h,a,b,end)
        switch=choice!=q
        future=g.binomial(256,np.where(switch,risk,.2))
        reward.append(valid*(.2-future/256-.025-.01*switch)/.1)
        log[:,k,0]=active
        log[:,k,1]=active*(action+1)
        log[:,k,2:]=np.column_stack((t,good,q,h,a,b,choice,future))*valid[:,None]
        times,signal=append(times,signal,t*valid,(a-b)*valid)
    r=np.array(reward)
    ret=r[::-1].cumsum(0)[::-1]
    adv=ret-(ret.sum(1,keepdims=True)-ret)/(N-1)
    valid=log[:,:,0].T.astype(bool)
    gradient=grad(np.array(states)[valid],w,np.array(dec)[valid],adv[valid],N)
    return np.c_[lo,hi],log,gradient,r.sum(0).mean()*.1,(log[:,:,2]>0).sum(1).mean()
def train(s,end,pred):
    g=gen(s,1);w=init(g,True);initial=[u.copy() for u in w]
    m=[u*0 for u in w];v=[u*0 for u in w];curve=[]
    for epoch in range(8):
        logs=[];onsets=[]
        for i in range(128):
            on,l,gr,gain,num=batch(g,w,pred,end)
            norm=step(w,m,v,gr,len(curve)+1)
            curve.append([gain,num,norm]);onsets.append(on);logs.append(l)
        save(f'history{s}_{epoch}',bounds=np.array(onsets,dtype='u1'),log=np.array(logs))
        print(s,'schedule',epoch,np.mean(curve[-128:],0),flush=True)
    book(f'actor{s}',w,initial,curve)
if __name__=='__main__':
    print(sys.version,np.__version__,platform.machine(),platform.system())
    for s,legacy,end in PAIRS:train(s,old(end,True),fit(s))
