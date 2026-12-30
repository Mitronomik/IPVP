"""New paired tapes, native histories and exhaustive fixed probes."""
from model import *
REFS=('fixed','cycle','bayesHidden','bayesCue','oracle')
def modes(arm):
    return ['own','reset']+(['erase'] if 'M' in arm else [])+(['flip'] if 'S' in arm else [])
def make(b):
    # [time, permutation, branch, example, physical id]
    coin=rng(4,b).integers(2,size=(12,64,3),dtype='i1')
    start=np.zeros(4,dtype=int);dest=np.array([0,0,1,2])
    ids=np.where(np.arange(12)[:,None]<6,start,dest)
    live=np.broadcast_to(PERM[np.arange(6)[None,:,None],ids[:,None,:]][...,None],(12,6,4,64))
    w=np.stack([coin[:,:,np.argsort(pm)] for pm in PERM],axis=1)
    y=np.where(live[...,None]==np.arange(3),1,w[:,:,None,:,:]*2-1).astype('i1')
    stable=np.broadcast_to((np.arange(4)==0)[None,:,None],(6,4,64))
    return coin,stable.ravel(),live.reshape(12,-1),y.reshape(12,-1,3)
def trajectory(w,arm,mode,stable,pay):
    x=obs(stable,arm,mode);n=len(stable);ix=np.arange(n)
    h=np.zeros((n,12));out=[]
    for t in range(12):
        if mode=='reset':h.fill(0)
        h,y,_=step(w,x[t],h)
        assert np.isfinite(y).all()
        a=y[:,:3].argmax(1);reward=pay[t,ix,a]
        update(x,t,a,reward,arm,mode)
        out.append(a+4*(reward<0))
    return np.array(out,dtype='i1').reshape(12,6,4,64)
def reference(name,stable,live,pay):
    n=len(stable);ix=np.arange(n);a=np.zeros(n,int)
    posterior=np.ones((n,3))/3;choices=[];history=[]
    for t in range(12):
        if name.startswith('bayes'):
            if t==6:
                keep=stable.astype(float) if name=='bayesCue' else np.full(n,.5)
                posterior=keep[:,None]*posterior+(1-keep[:,None])/3
            history.append(posterior.copy())
            a=posterior.argmax(-1)
        if name=='oracle':a=live[t]
        loss=pay[t,ix,a]<0
        choices.append(a+4*loss)
        if name=='cycle':a=(a+loss)%3
        if name.startswith('bayes'):
            posterior[ix,a]*=np.where(loss,0.,2.)
            posterior/=posterior.sum(1,keepdims=True)
    return np.array(choices,dtype='i1').reshape(12,6,4,64),history
def scripted(w,arm,mode):
    # [permutation, early-X,early-Y,late-X,late-Y,only-c (one axis), regime, time, action]
    n=6*5*2;ix=np.arange(n)
    stable=np.tile([True,False],30)
    a,b,c=np.repeat(PERM,10,axis=0).T
    failure=np.tile(np.repeat([0,1,2,3,-1],2),6)
    x=obs(stable,arm,mode);h=np.zeros((n,12));logits=[]
    for t,act in enumerate([a,b,a,b,c,c,c,None]):
        if mode=='reset':h.fill(0)
        h,y,_=step(w,x[t],h)
        if t>=6:logits.append(y[:,:3])
        if act is not None:update(x,t,act,np.where((t==5)|(t==failure),-1,1),arm,mode)
    z=np.stack(logits,axis=1).reshape(6,5,2,2,3)
    assert np.isfinite(z).all()
    if 'S' not in arm:assert np.array_equal(z[:,:,0],z[:,:,1])
    return z

def run():
    check()
    models={(arm,s):restore(read(f'fit{arm}{s}')['path'][-1]) for arm in ARMS for s in SEEDS}
    probes={}
    for arm in ARMS:
        probes[arm]=np.array([[scripted(models[arm,s],arm,mode) for s in SEEDS] for mode in modes(arm)])
    save('probes',**probes)
    for b in BLOCKS:
        coin,stable,live,pay=make(b)
        log={}
        for arm in ARMS:
            log[arm]=np.array([[trajectory(models[arm,s],arm,mode,stable,pay) for s in SEEDS] for mode in modes(arm)])
            assert (log[arm][:,:,:6,:,:,:]==log[arm][:,:,:6,:,:1,:]).all()
            if 'S' not in arm:assert (log[arm][:,:,:,:,0]==log[arm][:,:,:,:,1]).all()
        ref=[];belief=[]
        for name in REFS:
            acts,hist=reference(name,stable,live,pay);ref.append(acts)
            if hist:belief.append(hist)
        save(f'block{b}',**log,coin=coin,refs=np.stack(ref),belief=np.array(belief).reshape(2,12,6,4,64,3))
        print(b,'OK',flush=True)
if __name__=='__main__':run()
