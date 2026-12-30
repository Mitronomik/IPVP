"""Replay all 12 policies using only public inputs, chosen outcomes and fixed weights."""
from pathlib import Path
import hashlib
import sys
import numpy as np


def score(m,prefix,x):
    def get(k):
        return m[prefix+k]
    h = (x-get('mu'))/get('scale')
    for w,b in [('A','b'),('C','e')]:
        h = np.tanh(h@get(w)+get(b))
    delta = (h@get('F')+get('g')).reshape(*x.shape[:-1],3,4)
    return np.concatenate([np.zeros_like(delta[...,:1]),delta],axis=-1)/100


def replay(d,old,m,shadow=None):
    n,nw,ticks,nm = d['route'].shape
    assert (n,ticks)==(128,48)
    shape = n,nw,nm
    j = np.zeros(shape,int)
    spent = np.zeros_like(j)
    z = np.zeros(shape+(6,))
    ix = np.indices(shape)[:2]
    modes = list(d['modes'])
    for t in range(ticks):
        sig = d['alarm'][:,:,t]
        total = np.linalg.norm(sig,axis=-1)
        x0 = np.concatenate([sig*5,total[...,None]*8,d['sigma'][:,:,t]*10,
                             np.broadcast_to(d['width'][:,None,None]/6,(n,nw,1))],axis=-1)
        label = np.select((j==0,j<=6),(-1,0),default=j-6)
        cue = np.broadcast_to(d['cue'][:,:,t,None],shape)
        loc = d['loc'][:,:,t,None]
        data = np.concatenate((np.broadcast_to(x0[:,:,None],shape+(7,)),
                   label[...,None]==np.arange(3),cue[...,None]==np.arange(3),
                   (cue==label)[...,None],(j==loc+1)[...,None],z),axis=-1)
        h = np.tanh(data@old['final_a']+old['final_b'])
        old_score = h@old['final_c']+old['final_e']
        cost = np.concatenate((np.zeros(shape+(1,)),old_score),axis=-1)/100
        time = 48-t
        left = 16-spent
        budget = np.stack((left/16,np.full(shape,time/48),np.clip(left/time,0,2),
                           (left-time/3)/16),axis=-1)
        x = np.concatenate((data,old_score,budget),axis=-1)
        predictions = np.stack([score(m,f'm{i}_',x) for i in range(3)],axis=-1)
        if shadow is not None:
            np.testing.assert_allclose(cost[:,0,0],shadow['legacy'][:,t],rtol=0,atol=2.e-14)
            np.testing.assert_allclose(predictions[:,0,0],shadow['individual'][:,t],rtol=0,atol=2.e-14)
        expected = np.empty_like(j)
        for k,name in enumerate(modes):
            price = cost[:,:,k].copy()
            if name in ('short','medium','full'):
                h = ['short','medium','full'].index(name)
                price = predictions[:,:,k,h].mean(-1)
            elif name.startswith('seed'):
                price = predictions[:,:,k,2,:,int(name[-1])-1].copy()
            elif name=='threshold':
                price[...,2:] += float(m['threshold'])
            else:
                assert name in ('legacy','paced','reverse','clock','hold')
            if not t:
                price[...,1] = np.inf
            if name=='hold':
                chosen = np.zeros((n,nw),int)
            elif name in ('clock','reverse'):
                if t%3:
                    chosen = price[...,:2].argmin(-1)
                else:
                    chosen = price[...,2:].argmin(-1)+2 if name=='clock' else 3
            else:
                cap = t//3+1 if name=='paced' else 16
                price[...,2:] = np.where((spent[:,:,k]<cap)[...,None],price[...,2:],np.inf)
                chosen = price.argmin(-1)
            expected[:,:,k] = chosen
        np.testing.assert_array_equal(expected,d['route'][:,:,t])
        paid = expected>=2
        spent += paid
        assert (spent<=16).all()
        candidate = d['proposal'][ix[0],ix[1],t,expected]
        active = np.where(candidate==-1,j,candidate)
        np.testing.assert_array_equal(active,d['action'][:,:,t])
        mse = d['loss'][ix[0],ix[1],t,active]
        bill = mse+paid*.0006+(active!=j)*.00025
        np.testing.assert_allclose(bill,d['J'][:,:,t],rtol=0,atol=2.e-15)
        read = d['diag'][ix[0],ix[1],t,np.maximum(0,expected-2)]
        match = np.where(read==cue,1.,-1.)
        previous = d['cue'][:,:,t-1,None]
        same = np.where(previous==cue,1.,-1.) if t>=2 else np.zeros(shape)
        error = np.minimum(3.,10*mse)
        z[...,0] = np.where(paid&(cue>=0),.45*z[...,0]+.55*match,.94*z[...,0])
        z[...,1] = .65*z[...,1]+.35*same
        z[...,3] = error-z[...,2]
        z[...,2] = .85*z[...,2]+.15*error
        z[...,4],z[...,5] = same,paid
        j = active
    return d['route'].size


def load(path):
    with np.load(path,allow_pickle=False) as d:
        return dict(d)


def main(root,previous):
    weights = previous/'models.npz'
    if hashlib.sha256(weights.read_bytes()).hexdigest()!='c5899b7723153459f9b754589a1978a6060ce3d4009b90583cab988661280979':
        raise ValueError('H21 weights changed')
    old = load(weights)
    m = load(root/'models.npz')
    for part in ('test','confirm'):
        count = replay(load(root/(part+'.npz')),old,m,load(root/(part+'-shadow.npz')))
        print(part,count,'decisions matched with chosen feedback, individual H22 and H21 forecasts verified')


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B replay22.py RESULTS LIFE21_RESULTS')
    main(*map(Path,sys.argv[1:]))
