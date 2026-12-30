"""H25-S. Exchange only the purchased question schedules of independent starts."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys
import numpy as np

MODES = ['full','yoked','alternate','current','archive','threshold']
SWAP = np.array([0,1,10,11,8,9,6,7,4,5,2,3])
PAIRS = np.arange(256).reshape(4,2,32).transpose(0,2,1).reshape(128,2)


def environment(n,gap):
    assert n==256
    y = np.zeros((n,12,8),int)
    y[:,:,1:gap] = np.repeat([0,1,2,3,1,2],2)[None,:,None]
    y[:,:,gap+1:] = np.repeat([0,1,2,3,2,1],2)[None,:,None]
    return y


def donor(seed):
    rng = np.random.default_rng(seed+10197)
    other = np.empty((256,12),int)
    for i,j in PAIRS:
        order = rng.permutation(12)
        other[i] = 12*j+order
        other[j,order] = 12*i+np.arange(12)
    ix = other.ravel()
    np.testing.assert_array_equal(ix[ix],np.arange(len(ix)))
    return ix


def transplant(x,r,nets,gap):
    # At the first returning step, swap the previous hidden state and recorded feedback.
    j = (np.arange(256)[:,None]*12+SWAP).ravel()
    tick = 0
    original = x.infer
    def changed(models,h,features,body):
        nonlocal tick
        if tick==gap+1:
            np.testing.assert_array_equal(features[:,0],features[j,0])
            h = h[:,j]
            features = features[j]
        tick += 1
        return original(models,h,features,body)
    with patch.object(x,'infer',changed):
        y = x.play(r,'alternate',nets)
    assert tick==8
    return y['verdict'][:,gap+1].reshape(256,12)


def evaluate(x,d,nets,gap,seed):
    r = x.flat(d)
    rec = x.play(r,'full',nets)
    ix = donor(seed)
    q = rec['check'][ix]
    with patch.object(x,'select',lambda mode,scores,t,m,s:q[:,t].copy()):
        control = x.play(r,'full',nets)
    paths = [rec,control]+[x.play(r,k,nets) for k in MODES[2:]]
    d.update({k:np.stack([v[k].reshape(256,12,8) for v in paths],axis=-1)
              for k in ('check','action','route','verdict','J')})
    d.update(donor=ix,pairs=PAIRS,modes=np.array(MODES),gap=gap,worlds=np.array(x.WORLDS))
    d['substitution'] = transplant(x,r,nets,gap)
    np.testing.assert_array_equal(d['substitution'],d['verdict'][:,SWAP,gap+1,2])
    for address in range(3):
        bought = (d['check'][PAIRS]==address).sum((1,2))
        np.testing.assert_array_equal(bought[:,:,0],bought[:,:,1])


def summarize(d,gap,family):
    on = (np.arange(8)>=1)&(np.arange(8)!=gap)
    ok = d['verdict']==d['fault'][...,None]
    def average(z):
        return z[PAIRS].mean(axis=1)
    acc = average(ok[:,2:8][:,:,on].mean((1,2)))
    cost = average(d['J'].mean((1,2)))
    track = ok[:,:,gap-1:gap+3].all(2)
    joint = average((track[:,2:6]&track[:,8:12]).mean(1))
    diff = {}
    for j in (1,2):
        key = MODES[j]
        diff['acc_'+key] = acc[:,0]-acc[:,j]
        diff['joint_'+key] = joint[:,0]-joint[:,j]
        diff['cost_'+key] = cost[:,j]-cost[:,0]
    diff['cost_current'] = cost[:,3]-cost[:,0]
    tests = family(diff)
    by = lambda x: dict(zip(MODES,x.mean(0).tolist(),strict=True))
    normal = ok[:,:,gap+1,2]
    replaced = d['substitution']==d['fault'][:,:,gap+1]
    result = {}
    for label,sl in [('sustain',slice(2,6)),('reverse',slice(8,12))]:
        result[label] = dict(original=normal[:,sl].mean(),substituted=replaced[:,sl].mean())
    return dict(passed=all(r['passed'] for r in tests.values()),accuracy=by(acc),J=by(cost),joint=by(joint),
                tests=tests,history=result)


def main(choice,past,prior,life,out):
    for k,target in [('life25.py','2f933d07a346e129d2a4d1e45ae82a3099fc7a8c06aedeb37a0b0675b06bc831'),
                     ('results/models.npz','13edc5f4e3886c1e81ee66585293e9f99e4c60f625130d9c04db6ab0ba5806eb')]:
        assert hashlib.sha256((life/k).read_bytes()).hexdigest()==target
    sys.path.insert(0,str(life))
    import life25 as x
    ctx = x.setup(choice,past,prior)
    results = life/'results'
    w = ctx[0].read(results/'models.npz')
    nets = [{k[3:]:v for k,v in w.items() if k.startswith(f'm{i}_')} for i in range(3)]
    past_starts = [ctx[0].read(results/(part+'-physical.npz'))['start'] for part in x.PANELS]
    past_starts.append(ctx[2].arrays(ctx[2].H20,'diagnosis-raw')['start'])
    seen = {a.tobytes() for r in past_starts for a in r}
    assert len(seen)==896
    out.mkdir(exist_ok=False)
    report = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for part,seed,gap in [('test',251301,4),('confirm',251401,3)]:
            items = [(ctx[2].H20,s,i,None) for s in range(seed,seed+4) for i in range(64)]
            with patch.object(x,'settings',lambda n,rng,start:environment(n,gap)):
                raw,d = x.simulate(ctx,pool,items,(seed,1,*x.PANELS[part][2:]))
            before = len(seen)
            d['start'] = raw['start']
            seen.update(a.tobytes() for a in d['start'])
            assert len(seen)==before+256
            evaluate(x,d,nets,gap,seed)
            report[part] = summarize(d,gap,ctx[2].diagnosis.h.family)
            np.savez_compressed(out/(part+'.npz'),**d)
            print(part,seed,len(PAIRS),'pairs',report[part]['passed'],flush=True)
    report['passed'] = all(r['passed'] for r in report.values())
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=6 or not __debug__:
        raise SystemExit('transfer.py CHOICE_DIR LIFE21_DIR LIFE22_DIR LIFE25_DIR NEW_RESULTS')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
