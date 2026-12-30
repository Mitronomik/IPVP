"""Audit B-depth-19 by explicit archive traversal and independent arithmetic."""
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


def draws(n, seed):
    assert n % 4 == 0
    size = n // 4
    local = np.random.default_rng(seed).integers(0,size,(2000,n))
    for k in range(n):
        local[:,k] += (k // size)*size
    return local


def ratio(a, b, indices):
    """Repeat the clustered percentile calculation by indexing, not frequencies."""
    numerator = np.asarray(a).sum(axis=1)
    denominator = np.asarray(b).sum(axis=1)
    estimate = float(numerator.sum()/denominator.sum()) if denominator.any() else None
    d = denominator[indices].sum(axis=1)
    use = d > 0
    low = high = None
    if sum(use) >= 1900 and np.count_nonzero(denominator) > 1:
        points = sorted((numerator[indices[use]].sum(axis=1)/d[use]).tolist())
        def quantile(p):
            x = p*(len(points)-1)
            i = int(x)
            return points[i]+(points[i+1]-points[i])*(x-i)
        low, high = quantile(.025), quantile(.975)
    return dict(value=estimate, low=low, high=high, draws=int(sum(use)))


def inspect(source, start):
    """Check all four continuations, including those omitted from the forecast test."""
    with np.load(source, allow_pickle=False) as z:
        idx = list(z['modes']).index('full')
        panel, chosen = z['panel'], z['ledger'][:,idx]
        journal = z['log'][:,idx]
        names = ['full','nodes','scalar']
        order = list(z['variants'])
        scores = np.stack([z['scores'][:,:,order.index(k)] for k in names],axis=2)
        pred = np.stack([z['predictions'][:,:,order.index(k)] for k in names],axis=2)
        ids, law, warm = z['seeds'], z['law'], z['warm']
    assert panel.shape == (128,4,2,2,4,4) and chosen.shape == (128,4,4,4)
    assert scores.shape == (128,4,3,3) and journal.shape == (128,4,10)
    assert pred.shape == (128,4,3,3,2) and np.isfinite(pred).all()
    assert np.isfinite(scores).all() and (scores[...,0] == 0).all()
    assert ids.shape == (128,2) and law.shape == (128,4) and warm.shape == (128,)
    assert set(law.flatten()) <= {0,1}
    dim = np.empty((128,4),int)
    midpoint = np.empty((128,4,3))
    spread = np.empty_like(midpoint)
    pick = np.zeros_like(midpoint, dtype=bool)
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
            for col in range(3):
                for a in range(2):
                    x,y,z = pred[i,j,col,:,a]
                    m = mean([float(x),float(y),float(z)])
                    sd = sqrt((x-y)**2+(x-z)**2+(y-z)**2)/3
                    if n < 9:
                        assert abs(scores[i,j,col,a+1] - (m-sd/2)) < 1.e-12
                    if a == 0:
                        midpoint[i,j,col], spread[i,j,col] = m, sd
                        pick[i,j,col] = n < 9 and scores[i,j,col,1] > 0
            assert prior == pick[i,j,0]
            assert route == (np.argmax(scores[i,j,0]) if n < 9 else 0)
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
    gap = np.zeros((128,4))
    error = np.zeros_like(midpoint)
    value = np.zeros_like(midpoint)
    rows = []
    for i, (seed, number) in enumerate(ids):
        row = dict(source=int(seed),line=int(number))
        line = []
        for j in range(4):
            scores = [mean(utility[a,i,j].tolist()) for a in (0,1)]
            if not valid[i,j]:
                scores[1] = scores[0]
            else:
                gap[i,j] = scores[0]-scores[1]
                for col in range(3):
                    error[i,j,col] = (midpoint[i,j,col]-gap[i,j])**2
            decision = [scores[int(g)] for g in pick[i,j]]
            value[i,j] = [scores[0]-v for v in decision]
            record = dict(vs_F=scores[0]-decision[0], vs_G=scores[1]-decision[0])
            for col in (1,2):
                record['mse_'+names[col]] = float(error[i,j,col]-error[i,j,0])
                record['gain_'+names[col]] = decision[col]-decision[0]
            line.append(record)
        row.update({k:mean(r[k] for r in line) for k in line[0]})
        rows.append(row)
    baseline = mean(old[0].flatten().tolist())
    chosen = mean(float(old[int(pick[i,j,0]),i,j]) for i,j in np.ndindex(128,4))
    saved = dict(F=baseline, full=chosen, passed=chosen<=1.05*baseline)
    arrays = dict(ids=ids, warm=warm, law=law, width=dim, available=valid,
                  models=np.array(names), predictions=pred[...,0], gap=gap, mean=midpoint,
                  spread=spread, choice=pick, sqerr=error, value=value)
    return arrays, rows, saved


def group(arrays, col, width, resample):
    eligible = np.zeros((128,4), bool)
    selected, target = eligible.copy(), eligible.copy()
    errors, sd, forecast, achieved = [], [], [], []
    for i,j in np.ndindex(128,4):
        n = arrays['width'][i,j]
        if n == 9 or width is not None and n != width:
            continue
        eligible[i,j] = True
        target[i,j] = arrays['gap'][i,j] > 0
        sd.append(float(arrays['spread'][i,j,col]))
        errors.append(float(arrays['sqerr'][i,j,col]))
        if arrays['choice'][i,j,col]:
            selected[i,j] = True
            forecast.append(float(arrays['mean'][i,j,col]))
            achieved.append(float(arrays['gap'][i,j]))
    hits = selected & target
    return dict(eligible=int(eligible.sum()), useful=int(target.sum()), chosen=len(achieved),
                hits=int(hits.sum()), missed=int(target.sum()-hits.sum()),
                false_growth=int(selected.sum()-hits.sum()),
                lines_G=sum(1 for g in selected if any(g)),
                lines_F=sum(1 for g in eligible & ~selected if any(g)),
                precision=ratio(hits,selected,resample), recall=ratio(hits,target,resample),
                mse=mean(errors) if errors else None, spread=mean(sd) if sd else None,
                forecast_G=mean(forecast) if forecast else None,
                actual_G=mean(achieved) if achieved else None, gain=float(sum(achieved)/512))


def audit_one(path, out, part, start):
    arrays, rows, old = inspect(path, start)
    check_rows(out/f'lines_{part}.csv',rows)
    with np.load(out/f'effects_{part}.npz', allow_pickle=False) as z:
        assert set(z.files) == set(arrays)
        for k, expected in arrays.items():
            if k in ('mean','spread','gap','sqerr','value'):
                np.testing.assert_allclose(z[k],expected,atol=1.e-12,rtol=0,equal_nan=False)
            else:
                np.testing.assert_array_equal(z[k],expected)
    main = family({k:[r[k] for r in rows] for k in ('mse_nodes','mse_scalar','gain_nodes','gain_scalar')})
    controls = family({k:[r[k] for r in rows] for k in ('vs_F','vs_G')})
    groups = {'all':None,'width3':3,'width6':6}
    indices = draws(len(rows),start)
    by_width = {name:{k:group(arrays,j,w,indices) for k,w in groups.items()}
                for j,name in enumerate(('full','nodes','scalar'))}
    full = by_width['full']['all']
    coverage = full['lines_G'] >= 12 and full['lines_F'] >= 12
    primary = all(r['passed'] for r in main.values())
    practical = primary and old['passed'] and coverage and all(r['passed'] for r in controls.values())
    print(part, '128 line means, all arrays and 9 width groups verified')
    return dict(primary=primary,practical=practical,main=main,controls=controls,old=old,
                coverage=coverage,by_width=by_width,input_sha256=sha256(path.read_bytes()).hexdigest())

def audit(root, out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    root, out = Path(root), Path(out)
    expected = {name:audit_one(root/f'{name}.npz',out,name,start)
                for name,start in [('test',191101), ('confirm',191201)]}
    expected['passed'] = expected['test']['practical'] and expected['confirm']['practical']
    check(json.loads((out/'summary.json').read_text()), expected)
    print('12 paired t-tests, closed-testing corrections, retention and verdicts matched')
    print('PASS')


if __name__ == '__main__':
    audit(*sys.argv[1:])
