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


def gate(model,base,hist):
    pieces = [base]+[hist[...,-w:,:].mean(-2) for w in (1,3,12)]
    x = np.concatenate(pieces,axis=-1)
    result = []
    for i in range(3):
        get = lambda key: model[f'm{i}_'+key]
        z = (x-get('mu'))/get('scale')
        z = np.tanh(z@get('A')+get('b'))
        z = np.tanh(z@get('C')+get('d'))
        # 2 sigmoid(logit) - 1
        result.append(2/(1+np.exp(-(z@get('F')+get('g'))[...,0]))-1)
    return np.stack(result,axis=-1)


def paired_sample(pair,d,base,hist,left,time,lag):
    mask = (d['switch']+lag==time)
    for k,data in [('base',base),('history',hist),('tokens',left)]:
        pair[k][mask] = data[mask,8:,5]


def measure(pair,model):
    b = pair['base'][:,:,None,None]
    memory = pair['history'][:,None,:,None]
    rev = memory.copy()
    rev[...,-6:,:] = memory[...,-6:,:][...,::-1,:]
    both = np.concatenate((memory,rev),axis=3)
    scores = gate(model,np.broadcast_to(b,(128,2,2,2,35)),np.broadcast_to(both,(128,2,2,2,12,7)))
    eligible = (pair['tokens'][:,:,None,None]>0)
    return scores,eligible&(scores.mean(-1)>model['cut'])


def replay(d,old,m,model,values,p):
    hist = np.zeros((128,10,12,12,7))
    records = {offset:{k:np.zeros_like(p[k]) for k in ('history','base','tokens')} for offset in (5,6)}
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
        frozen = predictions[...,2,:,:].mean(-1)
        free = np.zeros_like(j) if t==0 else frozen[...,:2].argmin(-1)
        paid = frozen[...,2:].argmin(-1)+2
        gain = np.take_along_axis(frozen,free[...,None],-1)[...,0]-frozen[...,2:].min(-1)
        intensity = np.broadcast_to(np.log1p(100*total)[:,:,None],shape)
        base = np.concatenate((x,100*frozen[...,1:],100*gain[...,None],intensity[...,None]),axis=-1)
        for offset,pair in records.items():
            paired_sample(pair,d,base,hist,left,t,offset)
        hist[:,:,6] = 0.
        selected = [0,6,8,9,10]
        value = gate(model,base[:,:,selected],hist[:,:,selected])
        np.testing.assert_allclose(value[:,:,0],values['value'][:,:,t],rtol=0,atol=2.e-13)
        np.testing.assert_array_equal(free[:,:,0],values['free'][:,:,t,0])
        np.testing.assert_array_equal(paid[:,:,0],values['paid'][:,:,t,0])
        buy = np.zeros(shape,dtype=bool)
        buy[:,:,0] = value[:,:,0].mean(-1)>model['cut']
        buy[:,:,6] = value[:,:,1].mean(-1)>model['cut']
        for k in range(3):
            buy[:,:,k+8] = value[:,:,k+2,k]>model['cut']
        buy[:,:,1] = gain[:,:,1]>0
        buy[:,:,3] = gain[:,:,3]>model['price']
        buy[:,:,4] = (gain[:,:,4]>model['price']) | (t%8==0)
        buy[:,:,5] = t%3==0
        expected = np.where(buy&(left>0),paid,free)
        expected[:,:,7] = 0
        for k,fee,quota in [(2,.008,16),(11,0.,1+t//3)]:
            prices = cost[:,:,k].copy()
            if not t:
                prices[...,1] = np.inf
            prices[...,2:] += fee
            prices[...,2:] = np.where((spent[:,:,k]<quota)[...,None],prices[...,2:],np.inf)
            expected[:,:,k] = prices.argmin(-1)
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
        valid = paid&(read>=0)
        hist = np.roll(hist,-1,axis=3)
        hist[...,-1,:] = np.stack((paid,valid,valid&(cue>=0)&(cue!=read),error,intensity,
                                   active!=j,same),axis=-1)
        j = active
    for k,actual in records[6].items():
        np.testing.assert_allclose(actual,p[k],rtol=0,atol=2.e-13)
    for lag,row in records.items():
        score_list,buy = measure(row,model)
        if lag==6:
            np.testing.assert_allclose(score_list,p['score'],rtol=0,atol=2.e-13)
            np.testing.assert_array_equal(buy,p['buy'])
        if lag==5:
            assert (row['tokens']>0).all()
        print('s+',lag,'available',int((row['tokens'][:,0]>0).sum()),'positive decisions by source',
              buy[...,0].sum((0,1)).tolist(),'of 256 base states')
    return d['route'].size


def load(path):
    with np.load(path,allow_pickle=False) as d:
        return dict(d)


def main(root,previous,prior):
    old = previous/'models.npz'
    m = prior/'models.npz'
    assert hashlib.sha256(old.read_bytes()).hexdigest()=='c5899b7723153459f9b754589a1978a6060ce3d4009b90583cab988661280979'
    assert hashlib.sha256(m.read_bytes()).hexdigest()=='878d39c0a3e12d1067b0bbbe21feaf201a8eeb039f8e2c51db90a62c3fa7018c'
    for part in ('test','confirm'):
        print(part)
        count = replay(load(root/(part+'.npz')),load(old),load(m),load(root/'models.npz'),
                       load(root/(part+'-values.npz')),load(root/(part+'-probe.npz')))
        print(count,'choices, gate scores, 12-step history, eligibility and interventions verified')


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B replay23.py RESULTS LIFE21_RESULTS LIFE22_RESULTS')
    main(*map(Path,sys.argv[1:]))
