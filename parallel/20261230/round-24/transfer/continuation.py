"""H24-S. Matched post-reversal experience with unchanged H24 models."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

N,T = 128,48
GROUP = ['sustain','neutral','reverse','stable']
MODES = ['full','one','ema','free']


def simulate(x,ctx,pool,past,part,seed):
    good = x.PANEL[part][-1]
    settings = (seed,*x.PANEL[part][1:3],12,12,36,36,good)
    items = [(past,ctx[2].H20,s,i,None) for s in range(seed,seed+4) for i in range(32)]
    raw,base = x.simulate(pool,ctx,items,settings)
    # sustain uses a permanently swapped copy after t=12. Use matched,
    # healthy-memory measurements and couple equal-quality outcomes across paths.
    d = {k:v[:,[0,1]*4].copy() for k,v in base.items() if k in x.FIELDS}
    g = np.arange(8)[None,:,None]
    t = np.arange(T)
    flipped = ((g//2<2)&(t>=12))|((g//2==2)&(t>=12)&((t<24)|(t>=36)))
    random = (g//2==1)&(t>=24)&(t<36)
    best = np.where(random,-1,(g%2)^flipped)
    rng = np.random.default_rng(seed+7349)
    u = rng.random((N,1,T,2))
    inc = rng.integers(1,3,u.shape)
    correct = u<np.where(best[...,None]==np.arange(2),good,1/3)
    diag = (d['cause'][...,None]+inc*~correct)%3
    diag[:,2:4,24:36,1] = diag[:,2:4,24:36,0]
    d['diag'] = diag
    d['proposal'][...,2:] = np.where(diag==0,d['loc'][...,None]+1,diag+6)
    d.update(width=base['width'],seeds=base['seeds'],start=raw['start'],best=best[0])
    return d


def threshold(x,d,nets):
    # Same memory/hold controller, switch on one disagreement. Never inspect unbought data.
    n = len(d['width'])
    h = np.zeros((3,n,x.H))
    a,q = np.zeros((2,n),int)
    memory,answer = np.full((2,n),-1,int)
    err = np.zeros(n)
    trace = np.zeros((n,5))
    source = np.full(n,2)
    i = np.arange(n)
    rows = []
    for t in range(T):
        cue = d['cue'][:,t]
        paid = q>=2
        source = np.where(paid&(cue!=answer),5-source,source)
        match = np.where(cue==answer,1.,-1.)
        for k in range(2):
            ix = q==2+k
            trace[ix,k] = .5*(trace[ix,k]+match[ix])
            trace[ix,k+2] = .8*trace[ix,k+2]+.2*match[ix]
        trace[:,4] = .7*trace[:,4]+.3*np.minimum(50*err,3.)
        z = x.encode(d['alarm'][:,t],d['sigma'][:,t],d['width'],d['loc'][:,t],
                     cue,a,memory,answer,err,q,trace)
        h,y = x.step(nets,h,z)
        q = source.copy() if t%3==0 else (y[:,4]<0).astype(int)
        active = np.where(q==0,a,d['proposal'][i,t,q])
        err = d['loss'][i,t,active]
        J = err+.00025*(active!=a)+.0006*(q>=2)
        answer = d['diag'][i,t,q-2] if t%3==0 else np.full(n,-1)
        a,memory = active,cue
        rows.append(dict(route=q,action=a,J=J))
    return {k:np.stack([r[k] for r in rows],1) for k in rows[0]}


def roll(x,d,models,cut):
    r = dict(width=np.repeat(d['width'],8),**{k:d[k].reshape((-1,)+d[k].shape[2:]) for k in x.FIELDS})
    paths = [threshold(x,r,models) if k=='one' else x.play(r,k,models,cut) for k in MODES]
    d.update({k:np.stack([p[k].reshape(N,8,T) for p in paths],-1) for k in ('route','action','J')})
    d.update(pred=paths[0]['pred'].reshape(N,8,T,3),modes=np.array(MODES),group=np.array(GROUP))


def scores(d,family):
    q = d['route']
    for k in ('pred','action','J','route'):
        for g in (2,4):
            np.testing.assert_array_equal(d[k][:,:2,:24],d[k][:,g:g+2,:24])
    assert (q[:,:,:,:3]>=2).sum()==N*8*16*3
    assert (q[:,:,::3,:3]>=2).all() and ((q[...,3]>=2).sum(2)<=16).all()
    for k in ('alarm','cue','loc','sigma','loss','diag'):
        for g in (2,4):
            np.testing.assert_array_equal(d[k][:,:2,36],d[k][:,g:g+2,36])
    np.testing.assert_array_equal(d['diag'][:,2:4,24:36,0],d['diag'][:,2:4,24:36,1])
    v = {}
    detail = {}
    for i,k in enumerate(MODES):
        action = d['action'][...,i]
        paid = q[...,i]>=2
        cost = d['J'][...,i]
        detail[k] = dict(J=float(cost.mean()),buys=float(paid.sum(2).mean()),
                         holds=float((q[...,i]==0).sum(2).mean()),reads=float((q[...,i]==1).sum(2).mean()),
                         unchanged=float((action==np.roll(action,1,2))[:,:,1:].sum(2).mean()),
                         J_by_group=cost.reshape(N,4,2,T).mean((0,2,3)).tolist())
        if k=='free':
            continue
        def second(t,g):
            return q[:,2*g:2*g+2,t,i]!=np.array([2,3])
        start = ~second(9,0)
        changed = second(24,0)
        neutral = second(36,1)
        rev = ~second(36,2)
        joint = changed&neutral&rev
        detail[k].update(initial=start.mean(),changed=changed.mean(),neutral=neutral.mean(),
                         reversal=rev.mean(),sustain=second(36,0).mean(),joint=int(joint.sum()),
                         with_initial=int((joint&start).sum()))
        v[k] = joint.mean(1)
        if k=='full':
            diffs = dict(change=changed.mean(1)-.5,retain=neutral.mean(1)-.5,
                         reverse=rev.mean(1)-.5,contrast=neutral.mean(1)+rev.mean(1)-1.)
    diffs.update(joint=v['full']-v['one'],cost=(d['J'][...,1]-d['J'][...,0]).mean((1,2)))
    tests = family(diffs)
    p = d['pred'][:,:,36]
    gaps = ((p[...,2]-p[...,1])*np.tile([1,-1],4)).reshape(N,4,2)
    return dict(passed=all(r['passed'] for r in tests.values()),tests=tests,stats=detail,
                gap=gaps.mean((0,2)).tolist())


def main(choice,past,prior,life,out):
    for k,target in [('life24.py','a09439e91d33612e9fb92e3303cb83b5fed3596a54736d421571cb505342b397'),
                     ('results/models.npz','43defab2359ebfa6f3eb856d60d998c9d180bf77f26111b6a22b923afa074bf5')]:
        assert hashlib.sha256((life/k).read_bytes()).hexdigest()==target
    sys.path.insert(0,str(life))
    import life24 as x
    ctx = x.setup(choice,past,prior)
    results = life/'results'
    w = ctx[0].read(results/'models.npz')
    models = [{k[3:]:v for k,v in w.items() if k.startswith(f'm{i}_')} for i in range(3)]
    past_starts = [ctx[0].read(results/(part+'-physical.npz'))['start'] for part in x.PANEL]
    past_starts += [ctx[2].arrays(ctx[2].H20,part+'-raw')['start'] for part in ('diagnosis','routing')]
    seen = {a.tobytes() for r in past_starts for a in r}
    assert len(seen)==1088
    out.mkdir(exist_ok=False)
    report = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for part,seed in [('test',241301),('confirm',241401)]:
            d = simulate(x,ctx,pool,past,part,seed)
            before = len(seen)
            seen.update(a.tobytes() for a in d['start'])
            assert len(seen)==before+128
            roll(x,d,models,float(w['cut']))
            report[part] = scores(d,ctx[2].diagnosis.h.family)
            np.savez_compressed(out/(part+'.npz'),**d)
            print(part,seed,len(d['width']),'lines',report[part]['passed'],flush=True)
    report['passed'] = all(r['passed'] for r in report.values())
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=6 or not __debug__:
        raise SystemExit('continuation.py CHOICE_DIR LIFE21_DIR LIFE22_DIR LIFE24_DIR NEW_RESULTS')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
