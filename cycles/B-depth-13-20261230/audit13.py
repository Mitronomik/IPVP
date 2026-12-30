"""Recompute both selectors, training scales, all contrast families and coding controls in NumPy."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy import stats


def read(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def output(weights,x):
    norm = ((x-weights['x_mean'])/weights['x_std']).astype(np.float32)
    hidden = np.tanh(norm @ weights['0.weight'].T+weights['0.bias'])
    return (hidden @ weights['2.weight'].T+weights['2.bias'])*weights['y_std']+weights['y_mean']


def subset(d,tag):
    return {k[len(tag)+1:]:v for k,v in d.items() if k.startswith(tag+'_')}


def equal(a,b,epsilon=1e-10):
    np.testing.assert_allclose(a,b,rtol=0.,atol=epsilon)


def design(d):
    return np.stack([np.concatenate((d['x'],d['a'],sig),axis=-1) for sig in d['signal'].transpose(2,0,1,3)],axis=2)


def values(data):
    u = -data['totals'][...,:3].sum(-1)
    return ((u[...,1:]+u[...,0:1])/np.array([256,4224])).mean(2)


def outcomes(data):
    val = values(data)
    free = np.take_along_axis(val,data['a'][:,:,None,:],axis=2)
    return val[:,:,2:]-free


def verify_model(seed,lock):
    parent = Path(__file__).resolve().parents[1]
    path = parent/'B-depth-12-20261229'
    if not path.exists():
        path = parent/'depth12'
    model = path/'results'/f'model{seed-1000}.npz'
    assert hashlib.sha256(model.read_bytes()).hexdigest()==lock['selector_digest']
    old = subset(read(model),'split')
    weights = subset(lock,'model')
    for key,v in old.items():
        np.testing.assert_array_equal(v,lock['archive_'+key])
    train,cal = subset(lock,'train'),subset(lock,'cal')
    for d in (train,cal,lock):
        raw = output(old,d['x'])
        equal(raw,d['archive_raw'],2e-5)
        pred = (raw+old['shift']).reshape(*raw.shape[:-1],2,3)
        f,p = (pred[...,:1]+pred[...,1:]).transpose(2,0,1,3)
        f = np.where(d['free'][...,None]==lock['global_bias'],0.,f)
        np.testing.assert_array_equal(f>0,d['a'])
        np.testing.assert_array_equal(np.argmax(np.stack((np.zeros_like(f),f,p)),axis=0),d['old'])
    for k,z in [('x',design(train)),('y',outcomes(train))]:
        equal(z.mean((0,1,2)),weights[k+'_mean'])
        equal(z.std((0,1,2)).clip(min=1e-10),weights[k+'_std'])
    equal((outcomes(cal)-output(weights,design(cal))).mean((0,1,2)),weights['shift'],1e-7)
    pred = output(weights,design(lock))+weights['shift']
    equal(pred,lock['predicted'],1e-7)
    np.testing.assert_array_equal(pred>0,lock['buy'])
    for tag in ('natural','artificial'):
        q = design(lock)
        if tag=='artificial':
            q[...,-1] = 1
        for i,k in enumerate((-1,0,1)):
            q[...,-2] = np.where(q[...,-1],k,q[...,-2])
            alt = output(weights,q)+weights['shift']
            np.testing.assert_array_equal(alt>0,lock[tag][...,i])
    return float(abs(pred-lock['predicted']).max())


def score(lock,data):
    val = values(data)
    ga = np.take_along_axis(val,lock['a'][:,:,None],axis=2)
    gp = val[:,:,2:4]
    buy = lock['buy'][:,:,:2]
    selected = np.where(buy,gp,ga)
    simple = np.abs(lock['x'][...,2]-lock['x'][...,9])>=.1
    rule = np.where((lock['signal'][:,:,:2,0,None]>0)&[False,True],gp,ga)
    prior = np.where(lock['old'][:,:,None]==2,gp,ga)
    prob = np.zeros_like(ga)
    groups = 0
    for i in range(2):
        eligible = lock['free'][i]>lock['global_bias']
        if eligible.any():
            p = lock['a'][i,eligible].mean(0)
            prob[i,eligible,0] = p
            groups += int(np.sum((p>0)&(p<1)))
    perm = val[:,:,:1]+prob*(val[:,:,1:2]-val[:,:,:1])
    swapped = np.where(buy[:,:,::-1],gp,ga)
    return dict(archive=dict(G=(ga-val[:,:,:1]).mean(),F=(ga-val[:,:,1:2]).mean(),
                             count=(ga-np.where(simple[:,:,None,None],val[:,:,1:2],val[:,:,:1])).mean(),
                             permuted=(ga-perm).mean()),
                probes=dict(quality=(gp[:,:,0]-gp[:,:,1]).mean(),off=(selected-ga).mean(),
                            matched=(selected-swapped).mean()/2),
                practical=dict(G=(selected-val[:,:,:1]).mean(),P=(selected-gp).mean(),
                               rule=(selected-rule).mean(),old=(selected-prior).mean())),groups


def main(root):
    summary = json.loads((root/'summary.json').read_text())
    lines,errors = [],[]
    fingerprints = set()
    eligible_groups,disagree,better,worse,flat = 0,0,0,0,0
    clean_only,shuffled_only = 0,0
    for seed in range(53001,53014):
        lock = read(root/f'lock{seed}.npz')
        data = read(root/f'line{seed}.npz')
        assert seed==lock['seed']
        for d in (subset(lock,'train'),subset(lock,'cal'),dict(**lock,**data)):
            for kind in ('past_digest','digest'):
                for digest in d[kind].flat:
                    assert digest not in fingerprints
                    fingerprints.add(digest)
        errors.append(verify_model(seed,lock))
        panel,n = score(lock,data)
        eligible_groups += n
        lines.append(panel)
        a,b = lock['buy'][:,:,0],lock['buy'][:,:,1]
        clean_only += int(np.sum(a&~b))
        shuffled_only += int(np.sum(~a&b))
        gap = values(data)[:,:,2]-values(data)[:,:,3]
        delta = np.where(a,gap,-gap)
        disagree += int(np.sum(a!=b))
        better += int(np.sum((a!=b)&(delta>0)))
        worse += int(np.sum((a!=b)&(delta<0)))
        flat += int(np.sum((a!=b)&(delta==0)))
    assert better+worse+flat==disagree==clean_only+shuffled_only
    passed = {}
    for family,table in summary['families'].items():
        assert table.keys()==lines[0][family].keys()
        rows = {}
        for k,r in table.items():
            x = np.array([line[family][k] for line in lines])
            equal(x,r['paired'])
            equal(x.mean(),r['mean'])
            p = float(stats.ttest_1samp(x,0).pvalue) if np.ptp(x) else float(x[0]==0)
            equal(p,r['p'])
            interval = x.mean()+np.array([-1.,1.])*stats.sem(x)*stats.t.isf(.025,12)
            equal(interval,[r['low'],r['high']])
            rows[k] = p
        keys = sorted(rows,key=rows.get)
        holm = np.maximum.accumulate(np.array([rows[k] for k in keys])*np.arange(len(keys),0,-1)).clip(max=1)
        for k,p in zip(keys,holm):
            equal(p,table[k]['adj'])
            assert bool(p<=.05 and table[k]['low']>0)==table[k]['passed']
        passed[family] = all(t['passed'] for t in table.values())
    assert summary['archive']==(passed['archive'] and eligible_groups>0)
    assert summary['probes']==(passed['probes'] and disagree>0)
    assert summary['primary']==(summary['archive'] and summary['probes'])
    assert summary['practical']==(summary['primary'] and passed['practical']
                                and summary['families']['practical']['G']['mean']>=.0001)
    return dict(distinct_blocks=len(fingerprints),max_abs_error=max(errors),
                G_F_mixed_groups=eligible_groups,channels_differ=disagree,
                clean_only=clean_only,shuffled_only=shuffled_only,
                preferred_channel_better=better,preferred_channel_worse=worse,
                preferred_channel_equal=flat,families_passed=passed)


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit('python3 -B audit13.py results')
    print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))

