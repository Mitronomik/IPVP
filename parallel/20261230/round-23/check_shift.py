"""Independent replay and validation of H23-S. Uses only raw arrays and saved weights."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_1samp

eq = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=2.e-10,atol=2.e-13)


def read(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def predict(model,x,gate):
    outputs = []
    for k in range(3):
        prefix = f'm{k}_'
        h = (x-model[prefix+'mu'])/model[prefix+'scale']
        h = np.tanh(h@model[prefix+'A']+model[prefix+'b'])
        h = np.tanh(h@model[prefix+'C']+model[prefix+('d' if gate else 'e')])
        h = h@model[prefix+'F']+model[prefix+'g']
        # Twice the sigmoid minus one is equivalent to tanh at half the input.
        outputs.append(2/(1+np.exp(-h[...,0]))-1 if gate else h[...,8:12]/100)
    return np.stack(outputs,axis=-1)


def controller(x,z,history,left,t,old,frozen,decision):
    q = np.concatenate((x,z),axis=-1)
    h = np.tanh(q@old['final_a']+old['final_b'])
    legacy = h@old['final_c']+old['final_e']
    r = 48-t
    budget = np.stack((left/16,np.full(left.shape,r/48),np.clip(left/r,0,2),(left-r/3)/16),axis=-1)
    prior = np.concatenate((q,legacy,budget),axis=-1)
    future = predict(frozen,prior,False).mean(-1)
    free = ((t>0)&(future[...,0]<0.)).astype(int)
    paid = 2+np.argmin(future[...,1:],axis=-1)
    margin = np.where(free,future[...,0],0.)-future[...,1:].min(-1)
    intensity = np.log1p(x[...,2]*12.5)
    base = np.concatenate((prior,100*future,100*margin[...,None],intensity[...,None]),axis=-1)
    recent = [history[...,-span:,:].mean(-2) for span in (1,3,12)]
    votes = predict(decision,np.concatenate((base,*recent),axis=-1),True)
    return free,paid,margin,intensity,votes.mean(-1)>decision['cut']


MODES = ['full','h22','calibrated']
WORLDS = ['empty8','empty9','reading8','reading9','advice8','advice9']
SOURCES = ['empty','reading','advice']


def check_pairs(d,series,low,high):
    eq(d['modes'],MODES)
    eq(d['worlds'],WORLDS)
    eq(d['seeds'],[(s,i) for s in range(series,series+4) for i in range(32)])
    assert d['width'].shape==(128,) and np.isin(d['width'],(3,6)).all()
    s = d['switch']
    t = np.arange(48)
    assert s.shape==(128,) and np.issubdtype(s.dtype,np.integer) and np.isin(s,range(low,high+1)).all()
    before = t<s[:,None]
    for key in ('alarm','sigma','loc','cue','target','loss','diag','proposal','cause','route','action','J'):
        x = d[key]
        assert x.shape[:3]==(128,6,48) and np.isfinite(x).all()
        for w in (0,2,4):
            eq(x[:,w][before],x[:,w+1][before])
        if key in ('alarm','sigma','loc','cue','target'):
            for w in range(1,6):
                eq(x[:,0],x[:,w])
        if key in ('cause','loss','diag','proposal'):
            for w in (3,5):
                eq(x[:,1][~before],x[:,w][~before])
    for w in (0,2,4):
        eq(d['cause'][:,w],-1)
        eq(d['cause'][:,w+1][before],-1)
        assert np.isin(d['cause'][:,w+1][~before],(0,1,2)).all()
        eq(d['loss'][:,w],d['loss'][:,0])
        eq(d['route'][:,w][t<=s[:,None]],d['route'][:,w+1][t<=s[:,None]])
    eq(np.ptp(d['loss'][:,0],axis=-1),0.)
    assert (d['loss']>=0.).all()
    eq(d['diag'][:,0],-1)
    eq(d['diag'][:,2],d['diag'][:,4])
    eq(d['diag'][:,2],d['diag'][:,3])
    assert np.isin(d['diag'][:,2],(0,1,2)).all()
    p = d['proposal']
    assert np.issubdtype(p.dtype,np.integer)
    assert np.isin(p,(-1,1,2,3,4,5,6,7,8)).all()
    assert ((p<=d['width'][:,None,None,None])|(p>=7)).all()
    eq(p[...,0],-1)
    eq(d['cue'][:,:,0],-1)
    eq(p[...,1],np.where(d['cue']<0,-1,np.where(d['cue']==0,d['loc']+1,d['cue']+6)))
    eq(p[:,0,:,2:],-1)
    eq(p[:,2,:,2:],-1)
    eq(p[:,4],p[:,5])
    assert d['J'].shape==d['route'].shape==d['action'].shape==(128,6,48,3)


def replay(d,old,frozen,decision):
    # Recreate all decisions from pre-measurement inputs and selected feedback.
    shape = 128,6,3
    left = np.full(shape,16)
    state = np.zeros(shape,int)
    trace = np.zeros(shape+(6,))
    history = np.zeros(shape+(12,7))
    n,w,_ = np.indices(shape)
    for t in range(48):
        alarms = d['alarm'][:,:,t]
        magnitude = np.linalg.norm(alarms,axis=-1)
        spatial = np.concatenate((5*alarms,8*magnitude[...,None],10*d['sigma'][:,:,t],
                                np.broadcast_to(d['width'][:,None,None]/6,(128,6,1))),axis=-1)
        cue = np.broadcast_to(d['cue'][:,:,t,None],shape)
        label = np.select((state==0,state<=6),(-1,0),default=state-6)
        x = np.concatenate((np.broadcast_to(spatial[:,:,None],shape+(7,)),
                            label[...,None]==np.arange(3),cue[...,None]==np.arange(3),
                            (cue==label)[...,None],(state==1+d['loc'][:,:,t,None])[...,None]),axis=-1)
        free,paid,gain,intensity,ask = controller(x,trace,history,left,t,old,frozen,decision)
        ask[...,1] = gain[...,1]>0.
        ask[...,2] = gain[...,2]>decision['price']
        route = np.where((left>0)&ask,paid,free)
        eq(route,d['route'][:,:,t])
        buy = route>=2
        left -= buy
        assert left.min()>=0 and (t>0 or not (route==1).any())
        candidate = d['proposal'][n,w,t,route]
        updated = np.where(candidate<0,state,candidate)
        eq(updated,d['action'][:,:,t])
        error = d['loss'][n,w,t,updated]
        cost = error+.0006*buy+.00025*(updated!=state)
        np.testing.assert_allclose(cost,d['J'][:,:,t],rtol=0.,atol=2.e-15)
        dx = d['diag'][n,w,t,np.maximum(0,route-2)]
        known = buy&(dx>=0)
        stable = np.where(cue==d['cue'][:,:,t-1,None],1.,-1.) if t>=2 else np.zeros(shape)
        scaled = np.clip(10*error,0.,3.)
        trace[...,0] = np.where(buy&(cue>=0),.45*trace[...,0]+.55*np.where(dx==cue,1.,-1.),
                                .94*trace[...,0])
        trace[...,1] = .65*trace[...,1]+.35*stable
        trace[...,3] = scaled-trace[...,2]
        trace[...,2] = .85*trace[...,2]+.15*scaled
        trace[...,4] = stable
        trace[...,5] = buy
        history = np.roll(history,-1,axis=-2)
        history[...,-1,:] = np.stack((buy,known,known&(cue>=0)&(cue!=dx),scaled,intensity,
                                      updated!=state,stable),axis=-1)
        state = updated


def environment(d,series,low,high):
    # Recreate incident times and D0 physical losses, independently of controller decisions.
    s = np.random.default_rng(series+3700).integers(low,high+1,size=128)
    eq(s,d['switch'])
    rng = np.random.default_rng(series+80000)
    bounds = (4,12) if series==231301 else (2,8)
    kinds = np.empty((128,48),int)
    for row in kinds:
        value = rng.integers(3)
        idx = 0
        while idx<48:
            stop = idx+rng.integers(*bounds)
            row[idx:stop] = value
            idx = stop
            value = (value+rng.integers(1,3))%3
    faults = np.where(np.arange(48)>=s[:,None],kinds,-1)
    eq(faults,d['cause'][:,1])
    healthy = np.empty((128,48))
    losses = np.empty((128,48,9))
    alarms = np.empty((128,48,2))
    sigmas = np.empty((128,48,3))
    targets = np.empty((128,48),int)
    for i,(seed,number) in enumerate(d['seeds']):
        width = int(d['width'][i])
        # With zero recurrent state, the recurrent weight matrix makes no contribution.
        start = d['start'][i]
        j = 4*width+width*width
        a = start[:4*width].reshape(width,4)
        c = start[j:j+2*width].reshape(2,width)
        b = start[j+2*width:j+3*width]
        offset = start[j+3*width:j+3*width+2]
        for t in range(48):
            gen = np.random.default_rng([seed,number,t,2115])
            p,v = gen.uniform(-.75,.75,2),gen.uniform(-.5,.5,2)
            gen.uniform(-1,1,2)
            u = np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])[gen.integers(4)]
            base = .55*p+.71*(.58*v+.55*u)
            ideal = np.tanh(base)
            contrib = c*np.tanh(a@np.r_[p,u]+b)
            sizes = np.linalg.norm(contrib,axis=0)
            target = gen.choice(np.flatnonzero(sizes>=.5*sizes.max()))
            targets[i,t] = target
            gain = min(gen.uniform(.55,1.),.24/sizes[target],
                       .9*np.min((1.-np.abs(ideal))/np.maximum(np.abs(contrib[:,target]),1.e-12)))
            alarm = gain*contrib[:,target]
            alarms[i,t] = alarm
            drift = np.arctanh(ideal+alarm)-base
            gen.normal(0,.15,(4,2))
            pos = gen.uniform(-.75,.75,(32,2))
            vel = gen.uniform(-.5,.5,(32,2))
            cmd = gen.uniform(-1,1,(32,2))
            sigmas[i,t] = gen.choice([.004,.025,.085],size=3)
            z = .55*pos+.71*(.58*vel+.55*cmd)
            hidden = np.tanh(np.column_stack((pos,cmd))@a.T+b)
            clean = hidden@c.T+offset
            healthy[i,t] = np.mean((np.tanh(z)-clean)**2)
            row = losses[i,t]
            if faults[i,t]==-1:
                row[:] = healthy[i,t]
                continue
            if faults[i,t]==0:
                residual = np.tanh(z)-clean+gain*hidden[:,target,None]*c[:,target]
                repair = target+1
            elif faults[i,t]==1:
                residual = np.tanh(z+(cmd@u)[:,None]*drift)-clean
                repair = 7
            else:
                residual = np.tanh(z+drift)-clean
                repair = 0
            row[:] = np.mean(residual**2)
            if repair:
                row[repair] = healthy[i,t]
            row[8] = np.mean((residual-alarm)**2)
    eq(d['target'][:,0],targets)
    eq(d['sigma'][:,0],sigmas)
    for actual,expected in [(d['alarm'][:,0],alarms),(d['loss'][:,0,:,0],healthy),
                            (d['loss'][:,1],losses)]:
        np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-14)


def outcomes(d,summary):
    # Slices start strictly after the first divergent feedback, skips are retained.
    buy = d['route']>=2
    before = np.stack([buy[i,:,:s].sum(1) for i,s in enumerate(d['switch'])])
    late = np.stack([buy[i,:,s+1:s+6].sum(1) for i,s in enumerate(d['switch'])])
    gap = late[:,[1,3,5]]-late[:,[0,2,4]]
    for j,key in enumerate(MODES):
        eq((before[:,:,j]>=16).sum(0),summary['empty_stock'][key])
        close(before[:,:,j].mean(0),summary['before'][key])
        close(d['J'][...,j].mean(2).mean(0),summary['J'][key])
        close(gap[:,:,j].mean(0),summary['reaction'][key])
    lines = dict(zip(SOURCES,gap[:,:,0].T,strict=True))
    for k in ('reading','advice'):
        lines['drop_'+k] = lines['empty']-lines[k]
    report = summary['tests']
    assert set(report)==set(lines)
    pvals = {}
    for key,v in lines.items():
        rec = report[key]
        if np.ptp(v):
            test = ttest_1samp(v,0.)
            lo,hi = test.confidence_interval()
            p = float(test.pvalue)
        else:
            lo = hi = v[0]
            p = float(v[0]==0)
        close([rec[k] for k in ('mean','low','high','p')],[v.mean(),lo,hi,p])
        eq(rec['positive'],(v>0).sum())
        close(rec['series'],[a.mean() for a in np.split(v,4)])
        pvals[key] = p
    passed = set()
    for k,p in pvals.items():
        adjusted = min(1.,max(q*sum(v>=q for v in pvals.values()) for q in pvals.values() if q<=p))
        rec = report[k]
        close(rec['holm'],adjusted)
        good = adjusted<=.05 and rec['low']>0 and sorted(rec['series'])[1]>0
        assert good==rec['passed']
        if good:
            passed.add(k)
    eq(summary['transfer'],{'reading','advice'}<=passed)
    eq(summary['weaker'],{'drop_reading','drop_advice'}<=passed)
    return gap[:,:,0].sum(0).tolist()


def verify(shift,past,prior,life):
    models = []
    hashes = ['c5899b7723153459f9b754589a1978a6060ce3d4009b90583cab988661280979',
              '878d39c0a3e12d1067b0bbbe21feaf201a8eeb039f8e2c51db90a62c3fa7018c',
              '112130005e7e5b37e042cc6438dc3c4a371e4d1f89e6477669f3960c9a8fc312']
    for folder,digest in zip((past,prior,life),hashes,strict=True):
        f = folder/'models.npz'
        assert sha256(f.read_bytes()).hexdigest()==digest
        models.append(read(f))
    report = json.loads((shift/'summary.json').read_text())
    starts = set()
    for part,series,low,high in [('test',231301,18,30),('confirm',231401,29,40)]:
        d = read(shift/(part+'.npz'))
        starts.update(row.tobytes() for row in d['start'])
        check_pairs(d,series,low,high)
        environment(d,series,low,high)
        replay(d,*models)
        verified = outcomes(d,report[part])
        print(part,'6144 physical inputs, 6 matched worlds, 110592 choices and charges, 5 paired tests OK')
        print(part,'Full total additional probes after change (Empty, Reading, Advice)',verified)
    assert len(starts)==256
    eq(report['passed'],all(report[s]['transfer'] for s in ('test','confirm')))
    print('H23-S transfer',report['passed'],'weaker',all(report[s]['weaker'] for s in ('test','confirm')))


if __name__=='__main__':
    if len(sys.argv)!=5 or not __debug__:
        raise SystemExit('python3 -B check_shift.py SHIFT LIFE21_RESULTS LIFE22_RESULTS LIFE23_RESULTS')
    verify(*map(Path,sys.argv[1:]))
