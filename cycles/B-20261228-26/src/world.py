"""B26. The plant sees actions. It never gives the controller the fault or the target."""
import sys
import numpy as np
from cohort import ROOT,P,POOL,source,sha
sys.path.extend([str(P.parent/'B-20261228-21/src'),str(P.parent/'B-20261228-15/src')])
from neural import Adam,grad,init,output
from apparatus import read,save,same
GRID=np.arange(-12,13)/25.
TRAIN=np.array([-36,-28,-20,20,28,36],'i1')
TEST=np.array([-38,-32,-24,-18,18,24,32,38],'i1')
N=256
COST=.075
EDIT=.04
def parent(row):
    meta,d=read(source(row))
    assert meta['seed']==row['parent']
    p=d['theta'][0]
    return .5*np.tanh(p[:40].reshape(8,5)),p[40:].reshape(8,5).copy()

def pref(key,d):
    return {key+'_'+k:v for k,v in d.items()}

def draw(rng,shape,amps):
    return dict(amp=rng.choice(amps,shape),noise=rng.integers(-2,3,shape+(8,),dtype='i1'))

def steps(a,b,amp,noise,slot):
    # Each exercise creates a single offset in a prescribed task family.
    # Check that the actual parent 25G decoder selects this output. No rejection.
    signals=(a.T[slot]*amp[...,None]/100.+noise/100.)
    proposal=signals@b
    actual=np.abs(proposal).argmax(-1)
    assert np.all(actual==slot)
    value=np.take_along_axis(proposal,actual[...,None],-1)[...,0]
    assert (value*value>.004).all()
    # Sign reversal is before rounding. Grid is symmetric with no exact ties here.
    j=np.abs(GRID-value[...,None]).argmin(-1)
    assert np.all(j+np.abs(GRID+value[...,None]).argmin(-1)==24)
    return ((j-12)*4).astype('i1')

def success(amp,step,reverse):
    # Bounded by 0.38 + 0.48. Squared loss is proportional to the squared offset.
    residual=amp.astype('i4')+np.where(reverse,-step,step)
    return 5*residual**2<=amp.astype('i4')**2

def training(seed,a,b,n,with_skip):
    # Only one uniformly sampled work direction, one route and its outcomes per record.
    rng=np.random.default_rng(seed)
    mode=rng.integers(4,size=n,dtype='i1')
    fault=rng.integers(5,size=n,dtype='i1')
    slot=rng.integers(5,size=n,dtype='i1')
    route=rng.integers(3 if with_skip else 2,size=n,dtype='i1')
    data=draw(rng,(n,13),TRAIN)
    flips=(rng.integers(10,size=(n,9),dtype='i1')==0)
    step=steps(a,b,data['amp'],data['noise'],slot[:,None])
    hit=fault==slot
    hist=hit&(mode!=3)
    current=hit&((mode==0)|((mode==1)&(route==0)))
    internal=hit&(mode==0)
    rev=np.repeat(np.stack([hist,current,internal],1),[4,5,4],axis=1)
    ok=success(data['amp'],step,rev)
    future=success(data['amp'][:,9:],step[:,9:],~rev[:,9:])
    fail=(~ok[:,:9])^flips
    fail[route==2,4:]=False
    gain=future.mean(1)-ok[:,9:].mean(1)
    return dict(mode=mode,fault=fault,slot=slot,route=route,amp=data['amp'],step=step,
                flips=np.packbits(flips,axis=1),fail=np.packbits(fail,axis=1),
                before=np.packbits(ok[:,9:],axis=1),after=np.packbits(future,axis=1),gain=gain)

def panel(seed,a,b,n=N):
    rng=np.random.default_rng(seed)
    fault=rng.integers(5,size=n,dtype='i1')
    data=draw(rng,(n,5,41),TEST)
    step=steps(a,b,data['amp'],data['noise'],np.arange(5)[None,:,None])
    mixed=rng.choice(TEST,(n,32,5))
    noise=rng.integers(-2,3,(n,32,8),dtype='i1')
    # One common random tape for I,W,T,N and both possible routes.
    return dict(**data,step=step,fault=fault,mixed=mixed,mixnoise=noise,
                draw=rng.integers(10,size=(n,5,9),dtype='i1'),
                perm=rng.permutation(n*4).astype('i4'))

def feedback(d,level=1):
    n=len(d['fault'])
    mode=np.tile(np.arange(4),n)
    ix=np.repeat(np.arange(n),4)
    hit=d['fault'][ix,None]==np.arange(5)
    rev=hit&(mode[:,None]!=3)
    probes=np.stack([hit&(mode[:,None]<2),hit&(mode[:,None]==0)],-1)
    def loss(s,t,flip):
        ok=success(d['amp'][ix,:,s:t],d['step'][ix,:,s:t],flip[...,None])
        return (~ok)^(d['draw'][ix,:,s:t]<level)
    hist=loss(0,4,rev)
    offered=np.stack([loss(4,9,probes[...,k]) for k in range(2)],2)
    assert np.all(hist.reshape(n,4,5,4)[:,:3]==hist.reshape(n,4,5,4)[:,:1])
    return hist,offered

def states(b,d,loc):
    ix=np.arange(len(loc))//4
    idx=np.arange(len(loc))
    fault=d['fault'][ix]
    old=np.broadcast_to(b,(len(loc),8,5)).copy()
    old[idx[::4],:,fault[::4]]*=-1
    new=old.copy()
    mask=loc!=5
    new[idx[mask],:,loc[mask]]*=-1
    return old,new

def examine(a,b,d,state):
    # Use the modified matrix itself on fresh single and coupled tasks.
    ix=np.arange(len(state))//4
    amp=d['amp'][ix,:,9:]
    x=a.T[None,:,None,:]*amp[...,None]/100.+d['noise'][ix,:,9:]/100.
    q=x.reshape(len(ix),-1,8)@state
    q=q.reshape(len(ix),5,32,5)
    assert (np.abs(q).argmax(-1)==np.arange(5)[None,:,None]).all()
    v=np.diagonal(q,axis1=1,axis2=3).transpose(0,2,1)
    assert (v*v>.004).all()
    st=((np.abs(GRID-v[...,None]).argmin(-1)-12)*4).astype('i1')
    ok=success(amp,st,False)
    mix=d['mixed'][ix]/100.
    response=mix@a.T+d['mixnoise'][ix]/100.
    err=np.mean((mix+response@state)**2,(1,2))
    return st,ok,err
