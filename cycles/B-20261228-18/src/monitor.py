"""IPVP 18. Every arm scores only from the publicly available record of past inspections."""
from cohort import *
import numpy as np
import sys,io,zipfile,itertools
sys.path.insert(0,str(OLD/'src'))
from apparatus import read,save,digest,same
H=5
T=96
N=48
HIST=48
K=4
RATES=np.array([.002,.009,.035,.095])
GEN=40
POP=48
TASKS=24
ELITE=9
D=9*H+2*H+9
MODES=['frozen','frozen_reversed','learned','reversed','pooled','cold','periodic','rate_rule','known']
CONDITIONS=['unit24','unit12','unit48','prices','prices_other','switch']
LIMIT=[24,12,48,24,24,24]
def parent(i):
    g=POOL[i]['parent']
    with zipfile.ZipFile(P/f'artifacts/run_{g}.zip') as z:
        return np.load(io.BytesIO(z.read('policy.npy')),allow_pickle=False)
def expand(p):
    assert p.shape==(46,)
    return np.r_[p[:30],np.zeros(15),p[30:],np.zeros(3)]
def score(p,feat):
    batch=len(p)
    x=feat.reshape(batch,-1,9)
    h=np.tanh(x@p[:,:45].reshape(batch,9,H)+p[:,None,45:50])
    y=h@p[:,50:55,None]+x@p[:,55:,None]
    return y.reshape(feat.shape[:-1])
def test_worlds(g):
    rng=np.random.default_rng(g+11)
    r=np.array(list(itertools.permutations(range(4)))*2,dtype='u1')
    rng.shuffle(r)
    p=RATES[r]
    # One flag records at least one event since the preceding four-tick inspection.
    history=rng.random((N,HIST,K))<1-(1-p[:,None,:])**4
    price=np.where(rng.random((N,K)).argsort(axis=1).argsort(axis=1)<2,1,2).astype('u1')
    unit=np.ones_like(price)
    prices=np.stack([unit,unit,unit,price,3-price,unit])
    cap=np.repeat(np.array(LIMIT,dtype='i2')[:,None],N,axis=1)
    draws=rng.random((N,T,K))
    prob=np.broadcast_to(p[None,:,None,:],(len(LIMIT),N,T,K)).copy()
    prob[-1,:,T//2:]=RATES[3-r][:,None,:]
    return dict(rank=r,history=history,prices=prices,limit=cap,draw=draws,change=draws[None]<prob),prob
def practice_worlds(rng):
    # IID draws, independent instrument order, no test schedules or prescribed actions.
    p=np.exp(rng.uniform(np.log(.0015),np.log(.12),(TASKS,K)))
    price=1+(rng.random((TASKS,K))<.40).astype('i2')
    price[:TASKS//3]=1
    cap=rng.integers(10,53,TASKS,dtype='i2')
    history=rng.random((TASKS,HIST,K))<1-(1-p[:,None,:])**4
    event=rng.random((TASKS,T,K))<p[:,None,:]
    return history,price,cap,event
def observations(h,price):
    fee=.02*price
    last=.25+fee-.15*h[...,0,:]
    smooth=last.copy()
    best=last.copy()
    for t in range(1,HIST):
        last=.25+fee-.15*h[...,t,:]
        smooth=.5*(smooth+last)
        best=np.minimum(best,smooth)
    return last,smooth,best
def simulate(p,h,price,cap,events,*,modes=None,prob=None):
    """p either population of candidates or nine paired evaluation policies. Last index 4 means wait."""
    record=modes is not None
    n=len(p);m=len(cap)
    assert h.shape==(n,m,HIST,K)
    last,smooth,best=observations(h,price)
    hits=h.sum(axis=2,dtype=float)
    exposure=np.full((n,m,K),4*HIST,dtype=float)
    if record:
        cold=modes.index('cold')
        hits[cold]=0;exposure[cold]=0
        for z in [last,smooth,best]:z[cold]=.25+.02*price
    gap=np.zeros((n,m,K),dtype='i2')
    stale=np.zeros_like(gap,dtype=bool)
    remain=np.broadcast_to(cap,(n,m)).copy()
    mistakes=np.zeros((n,m),'i2')
    wait=np.zeros((n,1,9));wait[:,:,:3]=(.25-.22)*6
    constant=score(p,wait)
    feat=np.empty((n,m,K,9))
    feat[:,:,:,5]=.18*price
    feat[:,:,:,4]=exposure==0
    scores=np.empty((n,m,5));scores[:,:,4]=constant
    ii,jj=np.indices((n,m))
    ids=np.arange(K)
    if record:
        assert modes==MODES
        out={name:np.empty((n,m,T),'u1') for name in ['action','residual','corrected','spent']}
        # Scripted controls use the same hard feasibility mask as the neural selectors.
        pi=modes.index('periodic')
    for t in range(T):
        gap+=1
        stale |= events[None,:,t,:]
        feat[:,:,:,0]=6*(last-.22)
        feat[:,:,:,1]=6*(smooth-.22)
        feat[:,:,:,2]=6*(best-.22)
        feat[:,:,:,3]=np.log1p(gap.astype(float))/4
        feat[:,:,:,6]=np.log1p(80*hits/np.maximum(exposure,1.))
        feat[:,:,:,7]=3*np.minimum(1,remain/(T-t))[:,:,None]
        feat[:,:,:,8]=(T-t)/T
        scores[:,:,:K]=score(p,feat)
        if record:
            due=((cap-remain[pi:])*T < (t+1)*cap)
            scripts=gap[pi:].astype(float)
            scripts[1]*=np.sqrt((hits[pi+1]+.5)/(exposure[pi+1]+16)/price)
            scripts[2]*=np.sqrt(prob[:,t]/price)
            scores[pi:,:,:K]=-scripts
            scores[pi:,:,K]=np.where(due,0.,-1.e6)
        scores[:,:,:K][price>remain[:,:,None]]=np.inf
        choice=np.argmin(scores,axis=2)
        q=(choice[:,:,None]==ids)
        changed=(stale&q).any(axis=-1)
        paid=(q*price).sum(2,dtype='i2')
        remain-=paid
        assert np.all(remain>=0)
        stale&=~q
        loss=stale.sum(2)
        mistakes+=loss
        # The only world-dependent input to the policy update is the inspected discrepancy.
        measurement=.25+.02*paid-.15*changed
        key=(ii,jj,np.minimum(choice,3))
        take=choice<K
        last[key]=np.where(take,measurement,last[key])
        smooth[key]=np.where(take,.5*(smooth[key]+measurement),smooth[key])
        best[key]=np.minimum(best[key],smooth[key])
        exposure+=q*gap
        hits+=q*changed[:,:,None]
        gap[q]=0
        if record:
            feat[:,:,:,4][q]=0
            out['action'][:,:,t]=choice
            out['residual'][:,:,t]=loss
            out['corrected'][:,:,t]=changed
            out['spent'][:,:,t]=paid
    if not record:return mistakes
    out['mistakes']=mistakes
    out['remaining']=remain
    return out
def train(g,init):
    rng=np.random.default_rng(g+7)
    mean=init.copy();sd=np.full(D,.40)
    samples=[];errors=[];centres=[]
    for j in range(GEN):
        draws=rng.normal(mean,sd,size=(POP,D));draws[0]=mean
        h,price,cap,events=practice_worlds(rng)
        loss=simulate(draws,np.broadcast_to(h,(POP,*h.shape)),price,cap,events)
        elite=draws[loss.sum(1).argsort(kind='stable')[:ELITE]]
        mean=.25*mean+.75*elite.mean(0)
        sd=np.maximum(.035,.35*sd+.65*elite.std(axis=0))
        samples.append(draws);errors.append(loss);centres.append(mean.copy())
    return dict(candidates=np.array(samples),practice=np.array(errors),centres=np.array(centres),policy=mean)
def evaluate(g,init,final):
    worlds,prob=test_worlds(g)
    n=len(MODES);L=len(LIMIT)
    p=np.repeat(final[None],n,0);p[:2]=init
    h=worlds['history']
    rank=worlds['rank']
    mate=np.take_along_axis(rank.argsort(1),3-rank,axis=1)
    rev=np.take_along_axis(h,mate[:,None,:],axis=2)
    assert np.array_equal(np.take_along_axis(rev,mate[:,None,:],axis=2),h)
    histories=np.broadcast_to(h,(n,L,N,HIST,K)).astype(float)
    histories[[1,3]]=rev
    histories[4]=h.mean(2,keepdims=True)
    data=simulate(p,histories.reshape(n,L*N,HIST,K),worlds['prices'].reshape(-1,K),worlds['limit'].ravel(),
                 worlds['change'].reshape(L*N,T,K),modes=MODES,prob=prob.reshape(L*N,T,K))
    data={name:z.reshape(n,L,N,*z.shape[2:]) for name,z in data.items()}
    for k in ('action','residual','corrected','spent'):
        assert np.array_equal(data[k][:,0,:,:T//2],data[k][:,-1,:,:T//2])
    assert np.all(data['remaining']+data['spent'].sum(-1)==worlds['limit'][None])
    return {**worlds,**data}
def path(i):return ROOT/f"artifacts/run_{POOL[i]['seed']}.zip"
def execute(i,mode):
    assert i in range(len(POOL)) and mode in ('fit','verify')
    file=path(i);info=POOL[i];g=info['seed']
    if mode=='fit':assert not file.exists()
    init=expand(parent(i))
    trained=train(g,init)
    data=evaluate(g,init,trained['policy'])
    arrays=dict(initial=init,**trained,**data)
    meta=dict(**info,modes=MODES,conditions=CONDITIONS,ticks=T,n=N,history=HIST,rates=RATES.tolist(),
              fit=g+7,exam=g+11,generations=GEN,population=POP,tasks=TASKS,elite=ELITE)
    if mode=='fit':save(file,meta,arrays)
    m,obs=read(file);assert m==meta;same(arrays,obs)
    print(i,g,mode,'OK',hashlib.sha256(trained['policy'].tobytes()).hexdigest(),
          hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':execute(int(sys.argv[1]),sys.argv[2])
