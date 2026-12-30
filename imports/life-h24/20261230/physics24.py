"""Independent Life-H24 physical audit. D0 one-step replay adapted from Life-H23."""
from pathlib import Path
import sys
import numpy as np


def unpack(start,n):
    # Packed D0 order is A,B,C,b,c. The recurrent term vanishes at zero hidden state.
    a = start[:4*n].reshape(n,4)
    offset = 4*n+n*n
    c = start[offset:offset+2*n].reshape(2,n)
    b = start[offset+2*n:offset+3*n]
    bias = start[offset+3*n:offset+3*n+2]
    assert not start[offset+3*n+2:].any()
    return a,b,c,bias


def replay(weights,key,cause):
    a,b,c,bias = weights
    r = np.random.default_rng([*key,2115])
    p,v = r.uniform(-.75,.75,2),r.uniform(-.5,.5,2)
    r.uniform(-1,1,2)  # Replaced by a cardinal command in the initial incident.
    u = np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])[r.integers(4)]
    initial = np.concatenate((p,v,u))
    z = .55*p+.71*(.58*v+.55*u)
    y = np.tanh(z)
    h = np.tanh(a@np.concatenate((p,u))+b)
    contrib = np.zeros((6,2))
    contrib[:len(b)] = (c*h).T
    sizes = np.linalg.norm(contrib,axis=1)
    target = r.choice(np.flatnonzero(sizes>=sizes.max()/2))
    gain = min(r.uniform(.55,1.),.24/sizes[target],
               .9*np.min((1.-np.abs(y))/np.maximum(np.abs(contrib[target]),1.e-12)))
    alarm = gain*contrib[target]
    # In pre-tanh coordinates the channel perturbation is drift times the
    # projection on u. External drift is independent of the command.
    drift = np.arctanh(y+alarm)-z
    discrepancy = np.tanh(z+drift)-y-alarm
    offsets = r.normal(0,.15,(4,2))
    pos,vel,cmd = r.uniform(-.75,.75,(32,2)),r.uniform(-.5,.5,(32,2)),r.uniform(-1,1,(32,2))
    sigma = r.choice([.004,.025,.085],size=3)
    r.integers(4,size=3)  # H20 tariff draws precede the measurement noise.
    effect = r.normal(size=(6,2))*sigma[0]
    effect[len(b):] = 0.
    reading = r.normal(size=(3,2))*sigma[:,None]
    delayed = r.normal(0,.025,2)
    # The change of output contribution is the difference of the two
    # leave-one-out effects. Only the weakened unit contributes this term.
    if cause==0:
        activity = np.tanh((p+offsets)@a[target,:2]+u@a[target,2:]+b[target])
        delta = -gain*activity.mean()*c[:,target]
        effect[target] += delta
        reading[0] += delta
    for j,direction in enumerate((-1,0),1):
        raw = .55*p+.71*(.58*v+.55*direction*u)
        change = np.tanh(raw+drift*(0,direction,1)[cause])-np.tanh(raw)
        reading[j] += change
        if j==1:
            delayed += change
    base = .55*pos+.71*(.58*vel+.55*cmd)
    shift = (np.zeros((32,1)),(cmd@u)[:,None],np.ones((32,1)))[cause]
    truth = np.tanh(base+shift*drift)
    hidden = np.tanh(pos@a[:,:2].T+cmd@a[:,2:].T+b)
    clean = hidden@c.T+bias
    pred = clean.copy()
    if cause==0:
        pred -= gain*hidden[:,target,None]*c[:,target]
    # Nine possible active correction modes, including no correction and
    # restoration at an address that is absent or not currently affected.
    residual = np.repeat((truth-pred)[None],9,axis=0)
    if cause==0:
        residual[target+1] = truth-clean
    if cause==1:
        residual[7] = np.tanh(base)-pred
    residual[8] -= alarm
    return dict(initial=initial,target=target,loss_gain=gain,contrib=contrib,
                alarm=alarm,drift=drift,sigma=sigma,effect=effect,reading=reading,
                delayed=delayed,loss=(residual**2).mean((1,2)),alignment=discrepancy)



eq = np.testing.assert_array_equal


def check(values,target,key):
    assert values.shape==target.shape,key
    assert np.isfinite(values).all() and np.isfinite(target).all(),key
    np.testing.assert_allclose(values,target,atol=2.e-14,rtol=0,equal_nan=False,err_msg=key)
    return float(np.max(np.abs(values-target)))


def histories(d,seed,lo,hi):
    rng = np.random.default_rng(seed+80000)
    causes = []
    for _ in range(128):
        line,kind = [],rng.integers(3)
        while len(line)<48:
            line.extend([kind]*rng.integers(lo,hi+1))
            kind = (kind+rng.integers(1,3))%3
        causes.append(line[:48])
    eq(d['cause'][:,0],causes)
    s,b = d['bounds'].T
    # Draw once per line, step and channel. All 12 worlds share the same
    # uniforms and wrong-answer offsets even when the underlying cause differs.
    draws = np.random.default_rng(seed+3700)
    eq(s,draws.integers(10,15,128) if seed==241101 else draws.integers(14,19,128))
    eq(b,draws.integers(30,35,128) if seed==241101 else draws.integers(34,38,128))
    u = draws.random((128,48,3))
    rotation = draws.integers(1,3,(128,48,3))
    if seed==241101:
        assert np.isin(s,range(10,15)).all() and np.isin(b,range(30,35)).all()
        accuracy = .9
    else:
        assert np.isin(s,range(14,19)).all() and np.isin(b,range(34,38)).all()
        accuracy = .8
    changed = (np.arange(48)>=s[:,None])&(np.arange(48)<b[:,None])
    for w in range(12):
        cause = (np.array(causes)+changed*(w in (6,7)))%3
        eq(d['cause'][:,w],cause)
        eq(d['loc'][:,w],d['loc'][:,0])
        reliable = w%2 ^ (changed & (w in (2,3,10,11)))
        for ch in range(2):
            good = (reliable==ch)&~(changed&(w in (8,9)))
            check(d['reliability'][:,w,:,ch+1],np.where(good,accuracy,1/3),'sensor')
        cue = np.where(changed & (w in (4,5,10,11)),1/3,accuracy)
        check(d['reliability'][:,w,:,0],cue,'memory')
        for c in range(3):
            rel = d['reliability'][:,w,:,c]
            truth = np.roll(cause,1,axis=1) if c==0 else cause
            signal = np.where(u[:,:,c]<rel,truth,(truth+rotation[:,:,c])%3)
            if c==0:
                signal[:,0] = -1
                eq(signal,d['cue'][:,w])
            else:
                eq(signal,d['diag'][:,w,:,c-1])
    assert ((d['loc']>=0)&(d['loc']<d['width'][:,None,None])).all()
    eq(d['proposal'][...,0],-1)
    eq(d['cue'][:,:,0],-1)
    assert np.isin(d['diag'],[0,1,2]).all()
    assert np.isin(d['cue'][:,:,1:],[0,1,2]).all()
    labels = np.concatenate((d['cue'][...,None],d['diag']),axis=-1)
    expected = np.select((labels<0,labels==0),(-1,d['loc'][...,None]+1),default=labels+6)
    eq(d['proposal'][...,1:],expected)
    return changed


def audit(folder,name,base,lo,hi):
    with np.load(folder/(name+'-physical.npz'),allow_pickle=False) as raw:
        data = dict(raw)
    with np.load(folder/(name+'.npz'),allow_pickle=False) as public:
        assert not set(data).intersection(public.files)
        data.update(dict(public))
    eq(data['seeds'],[(s,i) for s in range(base,base+4) for i in range(32)])
    eq(data['width'],3+3*(data['seeds'][:,1]%2))
    eq(data['worlds'],'stableA stableB swapA swapB memoryA memoryB physicalA physicalB bothA bothB jointA jointB'.split())
    eq(data['modes'],'full alwaysA alwaysB alternate ema nohistory nofeedback free hold seed1 seed2 seed3'.split())
    changed = histories(data,base,lo,hi)
    results = []
    physical = np.empty((128,48,9))
    for i,(seed,line) in enumerate(data['seeds']):
        weights = unpack(data['start'][i],data['width'][i])
        for t in range(48):
            key = (seed,line,t)
            result = replay(weights,key,data['cause'][i,0,t])
            results.append(result)
            if changed[i,t]:
                # One additional D0 incident, shared between both physical mirrors.
                result = replay(weights,key,data['cause'][i,6,t])
            physical[i,t] = result['loss']
    value = {}
    for key in results[0]:
        arr = np.stack([case[key] for case in results])
        value[key] = arr.reshape(128,48,*arr.shape[1:])
    errors = {}
    for key in ('initial','loss_gain','drift','contrib','reading','effect','delayed'):
        errors[key] = check(value[key],data[key],key)
    errors['alignment'] = check(value['alignment'],np.zeros_like(value['alignment']),'alignment')
    for key in ('sigma','target'):
        for j in range(12):
            eq(data[key][:,j],value[key])
    alarms = np.repeat(value['alarm'][:,None],12,axis=1)
    errors['alarm'] = check(alarms,data['alarm'],'alarm')
    losses = np.repeat(value['loss'][:,None],12,axis=1)
    losses[:,6:8] = physical[:,None]
    errors['loss'] = check(losses,data['loss'],'all nine intervention losses')
    active,q = data['action'],data['route']
    assert active.shape==q.shape==(128,12,48,12)
    assert np.isin(active,np.arange(9)).all() and np.isin(q,np.arange(4)).all()
    assert not (q[:,:,0]==1).any() and ((q>=2).sum(axis=2)<=16).all()
    previous = np.zeros_like(active)
    previous[:,:,1:] = active[:,:,:-1]
    offered = np.take_along_axis(data['proposal'],q,axis=-1)
    eq(active,np.where(offered<0,previous,offered))
    billed = np.take_along_axis(losses,active,axis=-1)
    billed += .0006*(q>=2)+.00025*(active!=previous)
    errors['J'] = check(billed,data['J'],'J')
    print(name,len(results),'base incidents,',int(changed.sum()),'alternative causes,',
          32*len(results),'shared movements,',losses.size,'MSEs,',billed.size,'billed choices')
    print('Checked hidden bounds, changing causes, all memory cues, sensor labels and proposals.')
    print('Maximum absolute differences',errors)


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B physics24.py RESULTS')
    for name,base,lo,hi in [('test',241101,7,14),('confirm',241201,3,8)]:
        audit(Path(sys.argv[1]),name,base,lo,hi)
