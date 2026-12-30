"""Audit B-depth-17 by explicit archive traversal and independent arithmetic."""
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


def audit(source,out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    source = Path(source)/'test.npz'
    out = Path(out)
    with np.load(source,allow_pickle=False) as z:
        a,log,ids,laws = (z[k] for k in ('first','log','seeds','law'))
    assert a.shape==(128,3,2,4,4) and log.shape==(128,9,5,16)
    assert np.isfinite(a).all() and (a>=0).all()
    assert ids.shape==(128,2) and laws.shape==(128,5)
    assert np.isin(laws,[0,1]).all()
    rows = []
    transitions = [[0,0],[0,0]]
    curves = {}
    totals = {'direct':[],'reset':[],'inherit':[]}
    for i,rec in enumerate(log[:, :, 0]):
        s,j = 171101+i//32,i%32
        assert tuple(ids[i])==(s,j)
        width = 6 if j%2 else 3
        assert (rec[:,0]==width).all()
        before,after = int(rec[6,3]),int(rec[0,3])
        assert before in (0,1) and after in (0,1)
        transitions[before][after] += 1
        for plan,mode in enumerate([6,1,0]):
            action = after if plan else before
            row = rec[mode]
            assert tuple(row[1:4])==(width+3*action,2 if plan else action,action)
            assert row[4] in (0,1) and row[15]==8000*row[4] and row[14]==0
            assert np.max(np.abs(row[9:11]-a[i,plan,action,0,:2]))<1.e-12
            assert row[11]+12000-row[15]==a[i,plan,action,0,2]
            assert row[12]==a[i,plan,action,0,3]
        values = {}
        for plan,choice,g in np.ndindex(3,2,4):
            curr,old,mac,steps = a[i,plan,choice,g]
            dim = width+choice*3
            # Training two copies takes 2 gradient steps on 16 trajectories each.
            # Fresh forward passes use 24 current and 16 old, plus the parent before.
            charge = 0
            if g==0:
                charge = 12000
                if plan>0:
                    charge += 10*24*width*(6+width)
                    for n in (width,width+3):
                        charge += 10*(2*3*16+24+16)*n*(6+n)
                    assert rec[1,13]==rec[0,13]==charge-12000
            unit = 3*10*40*(dim**2+6*dim)
            assert steps==int(steps)>0
            assert 0<=810000-charge-steps*unit<unit
            assert mac==charge+steps*unit+120000
            values[plan,choice,g] = float((4*curr+old)/5 + mac/2.e9)
        for k,stage,act in [('direct',0,before),('reset',1,after),('inherit',2,after)]:
            totals[k].append(float(a[i,stage,act,3,1]))
        features = dict(source=s,line=j,width=width,law=int(laws[i,0]),before=before,after=after)
        results = {}
        for g in range(4):
            free = values[0,after,g]
            direct = values[0,before,g]
            reset = values[1,after,g]
            keep = values[2,after,g]
            pair = a[i,1,after,g]-a[i,2,after,g]
            assert pair[2]==pair[3]==0
            gain = reset-keep
            fields = dict(fixed_F=values[1,0,g]-values[2,0,g],
                          fixed_G=values[1,1,g]-values[2,1,g],carry=gain,
                          contrib_F=0. if after else gain,contrib_G=gain if after else 0.,
                          current=float(pair[0])*4/5,old=float(pair[1])/5,expense=0.,
                          switch=direct-free,trial=free-reset,vs_direct=direct-keep,
                          vs_fixed=values[0,0,g]-keep,inherit_loss=keep)
            for name,val in fields.items():
                results.setdefault(name,[]).append(val)
        for name,v in results.items():
            curves.setdefault(name,[]).append(v)
            features[name] = mean(v)
        features['late'] = results['carry'][-1]
        rows.append(features)
    print('128 paired lines, 384 initial deployments and 3072 continuation budgets checked')
    check_rows(out/'lines.csv',rows)
    with np.load(out/'effects.npz',allow_pickle=False) as z:
        expected = dict(ids=ids,**{k:[row[k] for row in rows] for k in ('width','law','before','after')},
                        **curves)
        assert set(z.files)==set(expected)
        for k,v in expected.items():
            if k in curves:
                np.testing.assert_allclose(z[k],v,rtol=0,atol=1.e-10,equal_nan=False)
            else:
                np.testing.assert_array_equal(z[k],v)
    cells = []
    for group,key,value in [('all',None,None),('width3','width',3),('width6','width',6),
                            ('law0','law',0),('law1','law',1),('chosen_F','after',0),('chosen_G','after',1)]:
        members = [i for i,row in enumerate(rows) if key is None or row[key]==value]
        if members:
            for g in range(4):
                counts = [curves['carry'][m][g] for m in members]
                cells.append(dict(group=group,generation=g+1,n=len(members),
                                  wins=sum(x>0 for x in counts),losses=sum(x<0 for x in counts),
                                  **{k:mean(col[m][g] for m in members) for k,col in curves.items()}))
    check_rows(out/'trajectory.csv',cells)
    print('All effects, both CSV tables and',len(cells),'trajectory cells verified')
    line_means = {k:[row[k] for row in rows] for k in (*curves,'late')}
    main = family({k:line_means[k] for k in ('fixed_F','fixed_G','carry','late')})
    extra = family({k:line_means[k] for k in ('vs_direct','vs_fixed')})
    old = {k:mean(v) for k,v in totals.items()}
    old['passed'] = all(old['inherit']<=1.05*old[k] for k in ('reset','direct'))
    primary = all(rec['passed'] for rec in main.values())
    practical = primary and all(rec['passed'] for rec in extra.values()) and old['passed']
    report = dict(main=main,controls=extra,old=old,primary=primary,practical=practical,
                  transitions=transitions,means={k:mean(v) for k,v in line_means.items()},
                  input_sha256=sha256(source.read_bytes()).hexdigest())
    check(json.loads((out/'summary.json').read_text()),report)
    print('All six paired tests, closed-testing corrections and both verdicts verified')
    print('PASS')


if __name__=='__main__':
    audit(*sys.argv[1:])
