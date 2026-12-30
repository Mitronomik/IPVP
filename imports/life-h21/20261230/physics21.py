"""Reconstruct Life-H21 one-step worlds and all physical scores from seeds and D0 weights.
Independent of all IPVP modules. The optional CHOICE_DIR is accepted for CLI compatibility.
"""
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


def audit(folder,name,base):
    with np.load(folder/(name+'-physical.npz'),allow_pickle=False) as raw:
        data = dict(raw)
    with np.load(folder/(name+'.npz'),allow_pickle=False) as public:
        data.update(dict(public))
    eq = np.testing.assert_array_equal
    eq(data['seeds'],[(s,i) for s in range(base,base+4) for i in range(32)])
    eq(data['width'],3+3*(data['seeds'][:,1]%2))
    eq(data['step'],np.tile(np.arange(48),(128,1)))
    assert np.isin(data['cause'],[0,1,2]).all()
    results = []
    for i,(seed,line) in enumerate(data['seeds']):
        weights = unpack(data['start'][i],data['width'][i])
        for t in range(48):
            results.append(replay(weights,(seed,line,t),data['cause'][i,t]))
    errors = {}
    for key in results[0]:
        arr = np.stack([case[key] for case in results])
        target = np.zeros_like(arr) if key=='alignment' else data[key].reshape(arr.shape)
        np.testing.assert_allclose(arr,target,atol=2.e-14,rtol=0,equal_nan=False,err_msg=key)
        errors[key] = float(np.max(np.abs(arr-target)))
        if key=='loss':
            losses = arr.reshape(128,48,9)
    active = data['action']
    assert np.isin(active,np.arange(9)).all()
    previous = np.zeros_like(active)
    previous[:,:,1:] = active[:,:,:-1]
    billed = losses[np.arange(128)[:,None,None,None],np.arange(48)[None,None,:,None],active]
    billed += .0006*(data['route']>=2)+.00025*(active!=previous)
    np.testing.assert_allclose(billed,data['J'],rtol=0,atol=2.e-14,equal_nan=False)
    errors['J'] = float(np.max(np.abs(billed-data['J'])))
    print(name,len(results),'incidents,',32*len(results),'movements,',losses.size,'MSEs,',billed.size,'billed choices')
    print('Maximum absolute differences',errors)


if __name__=='__main__':
    if len(sys.argv) not in (2,3) or not __debug__:
        raise SystemExit('python3 -B physics21.py LIFE_RESULTS [CHOICE_DIR]')
    for name,base in [('test',211101),('confirm',211201)]:
        audit(Path(sys.argv[1]),name,base)
