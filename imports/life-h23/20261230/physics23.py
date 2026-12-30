"""Independent Life-H23 physical audit. Reuses the Life-H21 one-step D0 reconstruction."""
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
    # Synthetic controls: no intervention works on healthy D0. At the final
    # opportunity W2 has a real, command-independent external drift.
    healthy = np.mean((np.tanh(base)-clean)**2)
    external = np.tanh(base+drift)-clean
    last = np.full(9,np.mean(external**2))
    last[8] = np.mean((external-alarm)**2)
    return dict(healthy=healthy,external=last,initial=initial,target=target,loss_gain=gain,contrib=contrib,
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
    left,right = (18,31) if seed==231101 else (29,41)
    s = np.random.default_rng(seed+3700).integers(left,right,size=128)
    eq(d['switch'],s)
    active = np.arange(48)>=s[:,None]
    physical = np.full((128,10,48),-1)
    for j in (0,6,7):
        physical[:,j] = causes
    for j in (4,9):
        physical[:,j] = np.where(active,causes,-1)
    physical[:,2,-1] = 2
    eq(d['cause'],physical)
    a,b = rng.integers(11,16,128),rng.integers(29,35,128)
    eq(d['bounds'],np.column_stack((a,b)))
    t = np.arange(48)
    high = (t<a[:,None])|(t>=b[:,None])
    draw = rng.random((128,48))
    honest = draw<np.where(high,.9,.1)
    honest[:,0] = False
    eq(d['high'],high)
    eq(d['honest'],honest)
    witness = d['witness']
    assert witness.shape==(128,48) and np.isin(witness,[0,1,2]).all()
    rotation = rng.integers(1,3,(128,48))
    for j in range(10):
        reliable = np.ones_like(high) if j==6 else t<a[:,None] if j==7 else high
        shifted = draw>=np.where(reliable,.9,.1)
        cue = (np.roll(witness,1,axis=1)+rotation*shifted)%3
        cue[:,0] = -1
        eq(d['cue'][:,j],cue)
        eq(d['loc'][:,j],d['loc'][:,0])
        memory = np.where(cue==-1,-1,np.where(cue==0,d['loc'][:,0]+1,cue+6))
        eq(d['proposal'][:,j,:,1],memory)
    assert ((d['loc']>=0)&(d['loc']<d['width'][:,None,None])).all()
    eq(d['proposal'][...,0],-1)
    for j in (4,6,7,9):
        ix = (d['cause'][:,j]!=-1)
        eq(d['diag'][:,j][ix],d['diag'][:,0][ix])
        eq(d['proposal'][:,j,:,2:][ix],d['proposal'][:,0,:,2:][ix])
    # Probe outcomes in W0 and last W2 are produced by the frozen diagnosis
    # models. Check their domain and repair consistency without importing them.
    physical = d['cause']!=-1
    labels = d['diag']
    commands = d['proposal'][...,2:]
    eq(labels[~physical],-1)
    eq(commands[~physical],-1)
    assert np.isin(labels[physical],[0,1,2]).all()
    assert ((commands==-1)|((commands>=1)&(commands<=d['width'][:,None,None,None]))|
            (commands==7)|(commands==8)).all()
    proposed = commands>0
    eq(labels[proposed],np.maximum(commands[proposed]-6,0))
    same = d['cause'][:,0,-1]==2
    for key in ('proposal','diag'):
        eq(d[key][same,2,-1],d[key][same,0,-1])


def audit(folder,name,base,lo,hi):
    with np.load(folder/(name+'-physical.npz'),allow_pickle=False) as raw:
        data = dict(raw)
    with np.load(folder/(name+'.npz'),allow_pickle=False) as public:
        assert not set(data).intersection(public.files)
        data.update(dict(public))
    eq(data['seeds'],[(s,i) for s in range(base,base+4) for i in range(32)])
    eq(data['width'],3+3*(data['seeds'][:,1]%2))
    eq(data['worlds'],'main null last false visible decoy high low quiet hidden'.split())
    eq(data['modes'],'full h22 threshold calibrated rare clock nohistory hold seed1 seed2 seed3 paced'.split())
    histories(data,base,lo,hi)
    results = []
    for i,(seed,line) in enumerate(data['seeds']):
        weights = unpack(data['start'][i],data['width'][i])
        for t in range(48):
            results.append(replay(weights,(seed,line,t),data['cause'][i,0,t]))
    value = {}
    for key in results[0]:
        arr = np.stack([case[key] for case in results])
        value[key] = arr.reshape(128,48,*arr.shape[1:])
    errors = {}
    for key in ('initial','loss_gain','drift','contrib','reading','effect','delayed'):
        errors[key] = check(value[key],data[key],key)
    errors['alignment'] = check(value['alignment'],np.zeros_like(value['alignment']),'alignment')
    for key in ('sigma','target'):
        for j in range(4):
            eq(data[key][:,j],value[key])
    changed = np.arange(48)>=data['switch'][:,None]
    alarms = np.repeat(value['alarm'][:,None],10,axis=1)
    alarms[:,1:4] *= .03
    alarms[:,2:4,-1] = value['alarm'][:,None,-1]
    for j in (4,5):
        alarms[:,j][~changed] *= .03
    errors['alarm'] = check(alarms,data['alarm'],'alarm')
    losses = np.broadcast_to(value['healthy'][:,None,:,None],(128,10,48,9)).copy()
    for j in (0,6,7):
        losses[:,j] = value['loss']
    for j in (4,9):
        losses[:,j][changed] = value['loss'][changed]
    losses[:,2,-1] = value['external'][:,-1]
    for j in range(10):
        errors['loss_W'+str(j)] = check(losses[:,j],data['loss'][:,j],'loss')
    errors['last_W2'] = check(value['external'][:,-1],data['loss'][:,2,-1],'W2 final')
    active,q = data['action'],data['route']
    assert active.shape==q.shape==(128,10,48,12)
    assert np.isin(active,np.arange(9)).all() and np.isin(q,np.arange(5)).all()
    assert not (q[:,:,0]==1).any() and ((q>=2).sum(axis=2)<=16).all()
    for j in (2,3):
        for key in ('alarm','target','sigma','loc','cue','cause','diag','proposal','loss','route','action','J'):
            eq(data[key][:,j,:47],data[key][:,1,:47])
    eq(q[:,2],q[:,3])
    for left,right in ((4,5),(8,9)):
        for key in ('alarm','target','sigma','loc','cue'):
            eq(data[key][:,left],data[key][:,right])
        for key in ('cause','diag','proposal','loss','action','J'):
            eq(data[key][:,left][~changed],data[key][:,right][~changed])
        through = np.arange(48)<=data['switch'][:,None]
        eq(q[:,left][through],q[:,right][through])
    for j in (4,5):
        eq(q[:,j][~changed],q[:,1][~changed])
    for j,bound in ((6,0),(7,1)):
        mask = np.arange(48)<data['bounds'][:,bound,None]
        eq(q[:,j][mask],q[:,0][mask])
    previous = np.zeros_like(active)
    previous[:,:,1:] = active[:,:,:-1]
    offered = np.take_along_axis(data['proposal'],q,axis=-1)
    eq(active,np.where(offered<0,previous,offered))
    billed = np.take_along_axis(losses,active,axis=-1)
    billed += .0006*(q>=2)+.00025*(active!=previous)
    errors['J'] = check(billed,data['J'],'J')
    print(name,len(results),'incidents,',32*len(results),'movements,',losses.size,'MSEs,',billed.size,'billed choices')
    print('W1-W3 prefixes through t=46 and W2-W3 routes match. Checked',128*9,'external final W2 losses.')
    print('W4-W5 and W8-W9 routes match through switch. W6-W7 match W0 before source changes.')
    print('Maximum absolute differences',errors)


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B physics23.py RESULTS')
    for name,base,lo,hi in [('test',231101,4,11),('confirm',231201,2,7)]:
        audit(Path(sys.argv[1]),name,base,lo,hi)
