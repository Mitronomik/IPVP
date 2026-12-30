from model import *
import platform,sys
N=128
def batch(g,w,end):
    onset=np.where(g.random(N)<.5,49,g.integers(5,38,N))
    x=start(N);t=np.zeros(N,int)
    active=np.ones(N,bool)
    states=[];dec=[];reward=[]
    log=np.zeros((N,12,10),dtype='u2')
    for k in range(12):
        p=policy(x,w)[2]
        a=(g.random((N,1))>=p.cumsum(1)).sum(1)
        states.append(x);dec.append(a)
        t=t+DELAY[a]
        valid=active&(t<=48)
        good=g.random(N)<np.where(t>=onset,.7,.03)
        q=g.integers(0,2,N)
        h=g.binomial(48,.2,N);n=g.binomial(64,.2,N)
        pa=np.where(good,.03,.37)
        y=g.binomial(64,pa)
        choice=terminal(q,h,n,y,end)
        switch=choice!=q
        future=g.binomial(256,np.where(switch,pa,.2))
        reward.append(valid*(.2-future/256-.025-.01*switch)/.1)
        log[:,k,0]=active
        log[:,k,1]=active*(a+1)
        log[:,k,2:]=np.column_stack((t,good,q,h,n,y,choice,future))*valid[:,None]
        active=valid
        x=update(x,n-y,np.minimum(t,48),k+1)
    r=np.array(reward)
    ret=r[::-1].cumsum(0)[::-1]
    adv=ret-(ret.sum(1,keepdims=True)-ret)/(N-1)
    valid=log[:,:,0].T.astype(bool)
    gradient=grad(np.array(states)[valid],w,np.array(dec)[valid],adv[valid],N)
    return onset,log,gradient,r.sum(0).mean()*.1,(log[:,:,2]>0).sum(1).mean()
def train(s,oldid):
    g=gen(s,0)
    w=init(g);initial=[u.copy() for u in w]
    end=old(oldid,0)
    m=[u*0 for u in w];v=[u*0 for u in w]
    curve=[]
    for epoch in range(8):
        logs=[];onsets=[]
        for i in range(128):
            on,l,gr,gain,num=batch(g,w,end)
            norm=step(w,m,v,gr,len(curve)+1)
            curve.append([gain,num,norm]);onsets.append(on);logs.append(l)
        save(f'history{s}_{epoch}',onset=np.array(onsets,dtype='u1'),log=np.array(logs))
        print(s,epoch,np.mean(curve[-128:],0),flush=True)
    assert np.isfinite(curve).all() and all(np.isfinite(u).all() for u in w)
    save('net'+str(s),curve=curve,**{f'initial{k}':v for k,v in enumerate(initial)},
         **{f'final{k}':v for k,v in enumerate(w)})
if __name__=='__main__':
    print(sys.version,np.__version__,platform.machine(),platform.system())
    for s,oldid in PAIRS:train(s,oldid)
