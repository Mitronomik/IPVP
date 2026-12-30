"""Independent chronological reconstruction using only frozen weights and the exam ledger.

All policies are replayed together. The offline shuffle and forced-type schedules
are defined by the recorded full path, which is independently checked at every tick.
"""
from pathlib import Path
import sys
import numpy as np


ORDER = ['full','always','never','hold','self','reverse','quiet','random','clock',
         'shuffle','type_self','type_reverse','type_quiet']
eq = np.testing.assert_array_equal


def schedules(seed,route):
    n,w,t = route.shape
    rng = np.random.default_rng(seed+15)
    slots = rng.uniform(size=(n,t)).argsort(axis=-1)<16
    kinds = rng.integers(2,5,size=(n,t))
    rng.uniform(size=(n,1,t))  # stream reserved for learning
    ix = np.c_[np.zeros(n,int),1+rng.uniform(size=(n,t-1)).argsort(axis=-1)]
    shuffle = route[np.arange(n)[:,None,None],np.arange(w)[None,:,None],ix[:,None,:]]
    return slots,kinds,shuffle


def features(d,t,active,trace):
    n,w,p = active.shape
    x = np.empty((n,w,p,21),dtype=float)
    a = d['alarm'][:,t]
    x[...,:2] = 5*a[:,None,None,:]
    x[...,2] = 8*np.sqrt((a*a).sum(-1))[:,None,None]
    x[...,3:6] = 10*d['sigma'][:,None,None,t,:]
    x[...,6] = d['width'][:,None,None]/6.
    label = np.array([-1,0,0,0,0,0,0,1,2])[active]
    cue = d['cue'][:,:,t,None]
    for j in range(3):
        x[...,7+j] = label==j
        x[...,10+j] = cue==j
    x[...,13] = label==cue
    x[...,14] = active-1==d['loc'][:,None,None,t]
    x[...,15:] = trace
    return x


def replay(d,weights,seed):
    eq(d['modes'],ORDER)
    n,w,ticks,p = d['route'].shape
    assert (w,ticks,p)==(3,48,13)
    recorded = d['route'][...,0]
    slots,kinds,shuffle = schedules(seed,recorded)
    eq(d['cue'][...,0],-1)
    eq(d['cue'][...,1:]==d['witness'][:,None,:-1],d['honest'][...,1:])
    cue = d['cue']
    read = np.where(cue<0,-1,np.where(cue==0,1+d['loc'][:,None,:],cue+6))
    eq(d['proposal'][...,1],read)
    eq(d['proposal'][...,2:],np.broadcast_to(d['probe'][:,None],cue.shape+(3,)))
    eq(d['proposal'][...,0],-1)
    a,b,c,e = (weights['final_'+k] for k in ('a','b','c','e'))
    assert (a.shape,b.shape,c.shape,e.shape)==((21,24),(24,),(24,4),(4,))
    active = np.zeros((n,w,p),int)
    used = np.zeros_like(active)
    trace = np.zeros((*active.shape,6))
    ix = np.arange(n)[:,None,None]
    worlds = np.arange(w)[None,:,None]
    error = 0.
    for t in range(ticks):
        x = features(d,t,active,trace)
        hidden = np.tanh(np.einsum('...i,ij->...j',x,a)+b)
        raw = (np.einsum('...i,ij->...j',hidden,c)+e)/100.
        score = np.zeros((*active.shape,5))
        score[...,1:] = raw
        error = max(error,float(np.max(abs(score[:,:,0]-d['scores'][:,:,t]))))
        np.testing.assert_allclose(score[:,:,0],d['scores'][:,:,t],rtol=0,atol=2.e-13)
        if t==0:
            score[...,1] = np.inf
        score[:,:,2,1] = np.inf
        score[...,2:] = np.where((used==16)[...,None],np.inf,score[...,2:])
        q = score[...,:2].argmin(-1)
        q[:,:,0] = score[:,:,0].argmin(-1)
        q[:,:,1] = int(t>0)
        q[:,:,2] = score[:,:,2].argmin(-1)
        q[:,:,3] = 0
        if t%3==0:
            q[:,:,4:7] = [2,3,4]
            q[:,:,8] = 2+score[:,:,8,2:].argmin(-1)
        q[slots[:,t],:,7] = kinds[slots[:,t],None,t]
        q[:,:,9] = shuffle[:,:,t]
        q[:,:,10:] = np.where((q[:,:,0]>=2)[...,None],[2,3,4],q[:,:,10:])
        eq(d['route'][:,:,t],q)
        paid = q>=2
        used += paid
        assert used.max()<=16
        offered = d['proposal'][ix,worlds,t,q]
        new = np.where(offered<0,active,offered)
        eq(d['action'][:,:,t],new)
        err = d['loss'][ix,t,new]
        bill = err+.00025*(new!=active)+.0006*paid
        np.testing.assert_allclose(bill,d['J'][:,:,t],rtol=0,atol=2.e-15)
        obs = d['diag'][ix,t,np.clip(q-2,0,2)]
        obs[~paid] = -1
        eq(d['selected'][:,:,t],obs[:,:,0])
        current = cue[:,:,t,None]
        stable = np.where(current==cue[:,:,t-1,None],1.,-1.) if t>=2 else 0.
        comparable = paid&(current>=0)
        discrepancy = np.minimum(3.,10*err)
        trace[...,0] *= np.where(comparable,.45,.94)
        trace[...,0] += comparable*np.where(obs==current,.55,-.55)
        trace[...,1] = .65*trace[...,1]+.35*stable
        trace[...,3] = discrepancy-trace[...,2]
        trace[...,2] = .85*trace[...,2]+.15*discrepancy
        trace[...,4] = stable
        trace[...,5] = paid
        active = new
    return error


def verify(root):
    with np.load(root/'models.npz',allow_pickle=False) as archive:
        weights = dict(archive)
    for name,seed in [('test',211101),('confirm',211201)]:
        with np.load(root/(name+'.npz'),allow_pickle=False) as data:
            delta = replay(dict(data),weights,seed)
        print(name,'239616 decisions under 13 policies verified. Max absolute full score difference',delta)


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B replay21.py LIFE_RESULTS')
    verify(Path(sys.argv[1]))
