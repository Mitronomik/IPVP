"""One shared test tape, three coupled trajectories. No gradient updates."""
from agent import *
MODES=['native','reset','masked']
def play(world,w,mode):
    p,m,pay,a,good=world
    x=obs(p);n=p.shape[1];idx=np.arange(n)
    if mode=='reset':x[:,:,1:]=0
    h=np.zeros((n,12));out=[]
    for t in range(T):
        if mode=='reset':h.fill(0)
        h,y,_=step(w,x[t],h)
        assert np.isfinite(y).all()
        act=y[:,:4].argmax(1)
        msg=m[t,idx,act];g=pay[t,idx,act]
        out.append(token(act,msg,g))
        if mode=='masked':g=np.where(g<0,40-(act!=3).astype(int),g)
        if mode!='reset':feedback(x,t,idx,act,msg,g)
    return np.stack(out)
def cycle(world):
    p,m,pay,_,_=world
    idx=np.arange(p.shape[1]);act=np.zeros(len(idx),int);out=[]
    for t in range(T):
        r=pay[t,idx,act]
        out.append(token(act,m[t,idx,act],r))
        act=(act+(r<0))%3
    return np.stack(out)
def run():
    check('LOCK.sha256')
    pool(True);eligible=read('test_pool')['eligible']
    weights=[restore(read('fit%d'%s)['path'][-1]) for s in SEEDS]
    for b in BLOCKS:
        t=tape(b,eligible,True);log=[];base=[]
        for panel in PANELS:
            world=env(t,panel)
            log.append([[play(world,w,mode) for w in weights] for mode in MODES])
            base.append(cycle(world))
        log=np.array(log).reshape(4,3,5,T,3,64)
        base=np.stack(base).reshape(4,T,3,64)
        for j,tau in enumerate(t['tau']):
            # Actions agree through the switch itself; observations agree strictly before it.
            y=log[:,:,:,:tau,:,j]
            assert (y==y[...,0:1]).all()
            z=log[:,:,:,tau,:,j]%4
            assert (z==z[...,0:1]).all()
        save('test%d'%b,**t,selected=log,cycle=base)
        print(b,'OK',flush=True)
if __name__=='__main__':run()
