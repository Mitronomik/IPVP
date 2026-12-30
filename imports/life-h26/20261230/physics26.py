"""Independent Life-H26 physical audit. D0 one-step replay adapted from Life-H25."""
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


def messages(d,seed):
    start,high,low,fresh = ((1,.96,.90,.92) if seed==261101 else (2,.88,.80,.82))
    shape = 128,8
    rng = np.random.default_rng(seed+2517)
    C = rng.integers(3,size=shape)
    D = (C+rng.integers(1,3,size=shape))%3
    draws = [(rng.random(shape),rng.integers(1,3,shape)) for k in range(5)]
    for w in range(12):
        eq(d['base'][:,w],C)
        eq(d['other'][:,w],D)
        eq(d['loc'][:,w],d['loc'][:,0])
        mode = w//2
        before = (0,1,2,3,1,2)[mode]
        after = (0,1,2,3,2,1)[mode]
        fault = np.zeros(shape,int)
        fault[:,start:5] = before
        fault[:,6:] = after
        eq(d['fault'][:,w],fault)
        archive = np.where(fault==1,D,C)
        current = np.where(np.isin(fault,(1,3)),D,C)
        instrument = np.where(fault==0,C,D)
        eq(d['old'][:,w],archive)
        eq(d['cause'][:,w],current)
        M,S = (low,high) if w%2 else (high,low)
        obs = [d['cue'][:,w],d['sensor'][:,w],*np.moveaxis(d['answer'][:,w],-1,0)]
        truth = (C,instrument,instrument,archive,current)
        for label,rate,v,(u,r) in zip(truth,(M,S,S,fresh,fresh),obs,draws):
            eq(v,np.where(u<rate,label,(label+r)%3))


def audit(folder,name,base):
    with np.load(folder/(name+'-physical.npz'),allow_pickle=False) as raw:
        data = dict(raw)
    data['all_loss'] = data.pop('loss')
    with np.load(folder/(name+'.npz'),allow_pickle=False) as public:
        assert not set(data).intersection(public.files)
        data.update(dict(public))
    eq(data['seeds'],[(s,i) for s in range(base,base+4) for i in range(32)])
    eq(data['width'],3+3*(data['seeds'][:,1]%2))
    eq(data['worlds'],'stableA stableB memoryA memoryB sensorA sensorB physicalA physicalB MS_A MS_B SM_A SM_B'.split())
    eq(data['modes'],'full threshold repeat current archive alternate nohistory forced hold seed1 seed2 seed3 closed h25'.split())
    messages(data,base)
    menu = np.argsort(np.random.default_rng(base+26000).random((128,8,3)),axis=2)
    for w in range(12):
        eq(menu[:,:,:2],data['offers'][:,w])
        eq(menu[:,:,2],data['missing'][:,w])
        assert (data['check'][:,w,:,12]!=menu[:,:,2]).all()
    # Reconstruct the three potential environments, whether observed or not.
    results = []
    for i,(seed,line) in enumerate(data['seeds']):
        weights = unpack(data['start'][i],data['width'][i])
        for cause in range(3):
            for t in range(8):
                results.append(replay(weights,(seed,line,t),cause))
    value = {}
    for key in results[0]:
        arr = np.stack([case[key] for case in results])
        value[key] = arr.reshape(128,3,8,*arr.shape[1:])
    errors = {}
    for key in ('initial','loss_gain','drift','contrib'):
        errors[key] = check(value[key][:,0],data[key],key)
    for key in ('reading','effect','delayed'):
        errors[key] = check(value[key],data[key],key)
    errors['all_loss'] = check(value['loss'],data['all_loss'],'all physical states')
    errors['alignment'] = check(value['alignment'],np.zeros_like(value['alignment']),'alignment')
    for key in ('sigma','target'):
        for j in range(12):
            eq(data[key][:,j],value[key][:,0])
    alarms = np.repeat(value['alarm'][:,:1],12,axis=1)
    errors['alarm'] = check(alarms,data['alarm'],'alarm')
    losses = value['loss'][np.arange(128)[:,None,None],data['cause'],np.arange(8)]
    errors['loss'] = check(losses,data['loss'],'all nine intervention losses')
    active,q,r = data['action'],data['check'],data['route']
    assert active.shape==q.shape==r.shape==(128,12,8,14)
    assert np.isin(active,np.arange(9)).all()
    assert np.isin(q,np.arange(3)).all() and np.isin(r,np.arange(4)).all()
    assert ((data['loc']>=0)&(data['loc']<data['width'][:,None,None])).all()
    previous = np.zeros_like(active)
    previous[:,:,1:] = active[:,:,:-1]
    paid = np.take_along_axis(data['answer'],q,axis=-1)
    label = np.select((r==1,r==2),(data['cue'][...,None],data['sensor'][...,None]),paid)
    correction = np.where(label==0,data['loc'][...,None]+1,label+6)
    eq(active,np.where(r==0,previous,correction))
    billed = np.take_along_axis(losses,active,axis=-1)
    billed += .0012 + .00025*(active!=previous)
    errors['J'] = check(billed,data['J'],'J')
    print(name,len(results),'potential cause cases,',128*8*32,'shared movements,',
          losses.size,'MSEs,',billed.size,'billed choices,',2*billed.size,'measurements')
    print('Checked hidden faults, archived and current causes, cache, sensor and all purchase outcomes.')
    print('Maximum absolute differences',errors)


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B physics26.py RESULTS')
    for name,base in [('test',261101),('confirm',261201)]:
        audit(Path(sys.argv[1]),name,base)
