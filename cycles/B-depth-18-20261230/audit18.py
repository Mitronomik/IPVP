"""Audit B-depth-18 by explicit archive traversal and independent arithmetic."""
import csv
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import sys
import numpy as np
from scipy import stats


def check(actual,expected):
    if isinstance(expected,dict):
        assert isinstance(actual,dict) and set(actual)==set(expected)
        for k,x in expected.items():
            check(actual[k],x)
    elif isinstance(expected,list):
        assert isinstance(actual,list) and len(actual)==len(expected)
        for a,b in zip(actual,expected):
            check(a,b)
    elif isinstance(expected,float):
        assert isinstance(actual,float) and abs(actual-expected)<1.e-10,(actual,expected)
    else:
        assert type(actual)==type(expected) and actual==expected,(actual,expected)


def family(lines):
    out = {}
    groups = len(next(iter(lines.values())))//4
    for name,y in lines.items():
        assert len(y)==groups*4
        m = mean(y)
        se = stdev(y)/sqrt(len(y))
        if se:
            p = float(stats.ttest_1samp(y,popmean=0).pvalue)
            lo,hi = stats.t.interval(.95,df=len(y)-1,loc=m,scale=se)
        else:
            p = float(m==0.)
            lo = hi = m
        out[name] = dict(mean=float(m),low=float(lo),high=float(hi),p=p,
                         series=[float(mean(y[i:i+groups])) for i in range(0,len(y),groups)],
                         positive=int(sum(x>0 for x in y)))
    # Closed testing with a Bonferroni local test, equivalent to Holm.
    from itertools import combinations
    for name,row in out.items():
        groups = [g for j in range(1,len(out)+1) for g in combinations(out,j) if name in g]
        p = min(1.,max(len(g)*min(out[key]['p'] for key in g) for g in groups))
        passed = p<=.05 and row['low']>0 and sorted(row['series'])[1]>0
        row.update(holm=p,passed=passed)
    return out


def check_rows(path,expected):
    with path.open(newline='') as stream:
        values = list(csv.DictReader(stream))
    assert len(values)==len(expected)
    for row,ref in zip(values,expected):
        assert set(row)==set(ref)
        for k,v in ref.items():
            check(type(v)(row[k]),v)


def recalculate(ids, width, valid, choice, f, g, old_f, old_g, digest):
    """Loop over individual snapshots. Compute shuffled loss by averaging peer choices."""
    lines = []
    horizons = {key: dict(eligible=0, useful=0, taken=0, missed=0, false_growth=0,
                          held=0, tied=0) for key in ('first','full','late')}
    changes = dict(gained=0, lost=0)
    old = {'F': [], 'G': [], 'pick': []}
    rates = np.zeros_like(width, dtype=float)
    varied = set()
    curves = {}
    n, decisions, horizon = f.shape
    cut = horizon - horizon//2
    for i, (seed, line) in enumerate(ids):
        row = dict(source=int(seed), line=int(line))
        for j in range(decisions):
            take = bool(choice[i,j])
            can_grow = bool(valid[i,j])
            assert can_grow or not take
            peers = [choice[i,k] for k in range(decisions)
                     if valid[i,k] and width[i,k]==width[i,j]] if can_grow else []
            if peers:
                rates[i,j] = sum(map(int, peers)) / len(peers)
                if any(peers) and not all(peers):
                    varied.add((i, int(width[i,j])))
            old['F'].append(float(old_f[i,j]))
            old['G'].append(float(old_g[i,j] if can_grow else old_f[i,j]))
            old['pick'].append(float(old_g[i,j] if take else old_f[i,j]))
            for k in range(horizon):
                F = float(f[i,j,k])
                G = float(g[i,j,k]) if can_grow else F
                pick = G if take else F
                delta = [G-pick if a else F-pick for a in peers]
                for key, value in dict(loss_F=F, loss_G=G, loss_pick=pick, growth=F-G,
                                       vs_F=F-pick, vs_G=G-pick,
                                       timing=mean(delta) if delta else 0.).items():
                    if key not in curves:
                        curves[key] = np.empty_like(f, dtype=float)
                    curves[key][i,j,k] = value
            if can_grow:
                seq = curves['growth'][i,j].tolist()
                late = mean(seq[cut:])
                changes['gained'] += int(seq[0] <= 0 < late)
                changes['lost'] += int(late <= 0 < seq[0])
                for name, effect in [('first', seq[0]), ('full', mean(seq)), ('late', late)]:
                    bucket = horizons[name]
                    bucket['eligible'] += 1
                    bucket['useful'] += int(effect > 0)
                    bucket['tied'] += int(effect == 0)
                    label = ('taken' if take else 'missed') if effect > 0 else (
                             'false_growth' if take else 'held')
                    bucket[label] += 1
        for key, arr in curves.items():
            row[key] = mean(arr[i].flatten().tolist())
            if key in ['vs_F', 'vs_G', 'timing']:
                row[key+'_late'] = mean(arr[i,:,cut:].flatten().tolist())
        lines.append(row)
    samples = {k:[row[k] for row in lines] for k in lines[0] if k not in ('source','line')}
    main = family({k:samples[k] for k in ('vs_F', 'vs_G', 'vs_F_late', 'vs_G_late')})
    controls = family({k:samples[k] for k in ('timing', 'timing_late')})
    retention = {k:mean(values) for k,values in old.items()}
    retention['passed'] = all(retention['pick'] <= 1.05 * retention[k] for k in ('F','G'))
    primary = all(row['passed'] for row in main.values())
    practical = primary and all(row['passed'] for row in controls.values()) and retention['passed']
    report = dict(primary=primary, practical=practical, main=main, controls=controls,
                  old=retention, means={k:mean(x) for k,x in samples.items()},
                  horizons=horizons, changes=changes, varying_groups=len(varied), input_sha256=digest)
    return curves, lines, rates, report


def inspect(source, start):
    """Check all four continuations, including those omitted from the forecast test."""
    with np.load(source, allow_pickle=False) as z:
        idx = list(z['modes']).index('full')
        panel, chosen = z['panel'], z['ledger'][:,idx]
        scores, journal = z['scores'][:,idx], z['log'][:,idx]
        ids, law, warm = z['seeds'], z['law'], z['warm']
    assert panel.shape == (128,4,2,2,4,4) and chosen.shape == (128,4,4,4)
    assert scores.shape == (128,4,3) and journal.shape == (128,4,10)
    assert ids.shape == (128,2) and law.shape == (128,4) and warm.shape == (128,)
    assert set(law.flatten()) <= {0,1}
    dim = np.empty((128,4),int)
    prediction = np.zeros((128,4,2))
    utility = np.zeros((2,128,4,4))
    old = np.zeros((2,128,4))
    budgets = 0
    for i, key in enumerate(ids):
        assert tuple(key) == (start+i//32, i%32)
        assert warm[i] == (160 if i&2 else 12)
        previous = 6 if i%2 else 3
        for j in range(4):
            route,action,n,post,prior,trial,ctrl = journal[i,j,:7]
            assert n == previous and n in (3,6,9)
            assert action in (0,1) and prior in (0,1)
            assert route == 2 or route == action
            assert post == n+3*action and post <= 9 and ctrl == 12000
            dim[i,j] = previous
            previous = int(post)
            if n < 9:
                prediction[i,j] = scores[i,j,:2]
                assert np.isfinite(prediction[i,j]).all()
                assert int(prediction[i,j,1] > prediction[i,j,0]) == prior
            else:
                assert route == 0
            initial = 10*24*n*(n+6)
            for q, steps in [(n, 5 if n == 3 else 4), (n+3, 2)]:
                initial += 10*(steps*3*16+24+16)*q*(6+q)
            assert trial == (initial if route == 2 else 0)
            for b,a in np.ndindex(2,2):
                block = panel[i,j,b,a]
                if n == 9 and (b or a):
                    assert not block.any()
                    continue
                q = n+3*a
                unit = 3*40*10*(q*q+6*q)
                if (b,a) == (int(route == 2), action):
                    assert np.max(np.abs(chosen[i,j]-block)) <= 1.e-12
                assert np.isfinite(block).all() and (block >= 0).all()
                for h,(curr,other,mac,k) in enumerate(block):
                    charge = 0 if h else (ctrl+b*initial)
                    assert k == int(k) > 0
                    assert mac == charge+unit*k and 0 <= 810000-mac < unit
                    if b == 0:
                        utility[a,i,j,h] = (4*curr+other)/5 + mac/2.e9
                    budgets += 1
                if b == 0:
                    old[a,i,j] = (block[2,1]+block[3,1])/2
    print(source.name, budgets, 'valid generation budgets and 512 deployed decisions matched')
    valid = dim < 9
    pick = prediction[...,1] > prediction[...,0]
    meta = dict(ids=ids, warm=warm, law=law, width=dim, available=valid, grow=pick,
                scores=prediction)
    return meta, utility, old


def audit_one(source, out, name, first_seed):
    meta, utility, old = inspect(source, first_seed)
    curves, lines, rates, report = recalculate(meta['ids'], meta['width'], meta['available'],
                                                meta['grow'], *utility, *old,
                                                sha256(source.read_bytes()).hexdigest())
    expected = dict(**meta, rates=rates, **curves)
    with np.load(out/f'effects_{name}.npz', allow_pickle=False) as z:
        assert set(z.files) == set(expected)
        for k, arr in expected.items():
            if k in curves:
                np.testing.assert_allclose(z[k], arr, atol=1e-12, rtol=0, equal_nan=False)
            else:
                np.testing.assert_array_equal(z[k], arr)
    check_rows(out/f'lines_{name}.csv', lines)
    groups = {}
    for i,j in np.ndindex(128,4):
        groups.setdefault('all',[]).append((i,j))
        if meta['width'][i,j] < 9:
            keys = ('eligible', 'pick_G' if meta['grow'][i,j] else 'pick_F',
                    f"width{meta['width'][i,j]}", f"warm{int(meta['warm'][i])}")
            for key in keys:
                groups.setdefault(key,[]).append((i,j))
    trajectory = []
    for key in ('all','eligible','pick_F','pick_G','width3','width6','warm12','warm160'):
        if key not in groups:
            continue
        members = groups[key]
        for h in range(4):
            values = {k:mean(float(v[i,j,h]) for i,j in members) for k,v in curves.items()}
            trajectory.append(dict(group=key, generation=h+1, n=len(members), **values))
    check_rows(out/f'trajectory_{name}.csv', trajectory)
    print(name, len(lines), 'line means,', len(trajectory), 'trajectory cells and all arrays matched')
    return report


def audit(root, out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    root, out = Path(root), Path(out)
    expected = {name:audit_one(root/f'{name}.npz',out,name,start)
                for name,start in [('test',181101), ('confirm',181201)]}
    expected['passed'] = expected['test']['practical'] and expected['confirm']['practical']
    check(json.loads((out/'summary.json').read_text()), expected)
    print('12 paired t-tests, closed-testing corrections, retention and verdicts matched')
    print('PASS')


if __name__ == '__main__':
    audit(*sys.argv[1:])
