"""D-invest-14. Paired, independent online learners. No hidden regime supplied."""
import numpy as np
from prior.model import design, fwd, save, read, SEEDS
R=64
N=384
M=128
WORLDS=('L','E','N','D13')
def gen(s,k):
    return np.random.default_rng([2026122914,s,k])
def plans(k,s):
    p=np.load(f'prior/net{s}.npz')
    w=[p['final'+str(i)] for i in range(6)]
    length=len(k)
    x=np.full_like(k,-1)
    def score(inds,d):
        return fwd(design(x[inds],d,.02,.1),w)[2][:,0]
    start=np.full((length,17),np.nan)
    pause=np.full((length,64),np.nan)
    n=np.full(length,17,'i1')
    for j in range(17):
        ids=np.flatnonzero(n==17)
        v=score(ids,0)
        start[ids,j]=v
        n[ids[v<=0]]=j
        if j<16:
            buy=ids[v>0];x[buy,j]=k[buy,j]
    t=np.where((n>0)&(n<17),65,0).astype('i1')
    for d in range(1,65):
        ids=np.flatnonzero(t==65)
        if not len(ids):break
        v=score(ids,d)
        pause[ids,d-1]=v
        t[ids[v>0]]=d
    return dict(n=n,t=t,archive=x,start=start,pause=pause)
def draw(g,p,size):
    ok=np.flatnonzero((p['t']>=1)&(p['t']<=40))
    return g.choice(ok,(R,size))
def data(s):
    g=gen(s,3)
    pools=[]
    for i,size in [(1,N),(2,M)]:
        a=read('pool'+str(i))
        p=plans(a['k'],s)
        save(f'plans{s}_{i}',**p)
        ix=draw(g,p,size)
        t=p['t'][ix];n=p['n'][ix]
        z=np.stack([t/40.,n/16.,p['start'][ix,n],p['pause'][ix,t-1]],2)
        assert np.isfinite(z).all() and (z[:,:,2]<=0).all() and (z[:,:,3]>0).all()
        counts=p['archive'][ix]
        odds=np.where(counts<0,1.,1.4**counts*.6**(8-counts)).prod(2)
        pools.append(dict(index=ix,t=t,x=z,b=odds/(1+odds),state=a['state'][ix]))
    a={key:np.concatenate([p[key] for p in pools],1) for key in pools[0]}
    a['coin']=g.random((R,N))
    a['force']=g.integers(0,2,(R,N),dtype='i1')
    a['change']=g.random((R,N+M,2))
    a['u']=g.random((R,N+M,2,8))
    # Split the raw uniforms for transfer, without quantization.
    for i,v in enumerate(np.split(a['u'],2)):save(f'u{s}_{i}',u=v)
    save('inputs'+str(s),**{k:v for k,v in a.items() if k!='u'})
    return a
def environment(a,world):
    t=a['t']
    days=np.stack([t,t+24],2)
    if world=='D13':
        u=a['change']
        first=a['state']^(u[:,:,0]<(1-.96**t)/2)
        second=first^(u[:,:,1]<(1-.96**24)/2)
        good=np.stack([first,second],2)
        expected=.1+.4*(a['state'][:,:,None]-.5)*.96**days
        oracle=.1+.4*(a['b'][:,:,None]-.5)*.96**days
    else:
        good={'L':days>24,'E':days<=24,'N':np.zeros_like(days,bool)}[world]
        good[:,:8]=False
        expected=oracle=np.where(good,.3,-.1)
    k=(a['u']<np.where(good,.7,.5)[:,:,:,None]).sum(3).astype('i1')
    gain=np.concatenate([k/4.-1.-.1,np.zeros((*t.shape,1))],axis=2)
    return dict(k=k,gain=gain,expected=np.dstack((expected,np.zeros_like(t))),
                oracle=np.argmax(np.dstack((oracle,np.zeros_like(t))),2).astype('i1'),good=good)
def initialize(s):
    a=gen(s,4).uniform(-np.sqrt(6/16),np.sqrt(6/16),(R,4,12))
    return [a,np.zeros((R,12)),np.zeros((R,12,2)),np.tile([.02,0.],(R,1))]
def forward(w,x):
    hidden=np.tanh(np.einsum('ri,rij->rj',x,w[0])+w[1])
    return hidden,np.einsum('ri,rij->rj',hidden,w[2])+w[3]
def update(w,x,hidden,values,action,pay):
    e=(action[:,None]==np.arange(2))*(values-pay[:,None])
    delta=(1.-hidden**2)*np.einsum('rij,rj->ri',w[2],e)
    w[0]-=.025*x[:,:,None]*delta[:,None,:]
    w[1]-=.025*delta
    w[2]-=.025*hidden[:,:,None]*e[:,None,:]
    w[3]-=.025*e
def choose(v):
    return np.argmax(np.column_stack([v,np.zeros(R)]),axis=1).astype('i1')
def policy(s,x,coin,force,reveal,kind):
    w=initialize(s)
    total=w[3].copy();count=np.ones_like(total)
    traces={}
    actions=np.zeros((R,N+M),'i1')
    preds=np.zeros((R,N+M,2))
    receipts=np.zeros((R,N+M))
    for j in range(N+M):
        if j in (0,8,N):
            for i,z in enumerate(w if kind=='net' else (total,count)):
                traces[f'step{j}_p{i}']=z.copy()
        inputs=x[:,j]
        if kind=='net':hidden,v=forward(w,inputs)
        else:v=total/count
        preds[:,j]=v
        act=choose(v)
        if j<N:act=np.where(coin[:,j]<.12,force[:,j],act)
        actions[:,j]=act
        pay=reveal(j,act)
        receipts[:,j]=pay
        if j<N:
            if kind=='net':update(w,inputs,hidden,v,act,pay)
            else:
                took=(act[:,None]==np.arange(2))
                total+=took*pay[:,None]
                count+=took
    assert np.isfinite(preds).all()
    return dict(**traces,pred=preds,act=actions,pay=receipts)
def run():
    for i in (1,2):
        g=gen(0,i);state=g.random(8192)<.5
        k=g.binomial(8,np.where(state,.7,.5)[:,None],(8192,16)).astype('i1')
        save('pool'+str(i),state=state,k=k)
    for s in SEEDS:
        a=data(s)
        for world in WORLDS:
            env=environment(a,world)
            save(f'out{s}_{world}',**env)
            def reveal(j,act):
                return env['gain'][np.arange(R),j,act]
            for kind in ('net','table'):
                z=policy(s,a['x'],a['coin'],a['force'],reveal,kind)
                save(f'{kind}{s}_{world}',**z)
            print('saved',s,world,flush=True)
if __name__=='__main__':run()
