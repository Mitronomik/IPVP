"""Audit D-routing-15 from Life-H15 arrays. No simulator or policy imports."""
from itertools import permutations
import json
from pathlib import Path
import sys
import numpy as np
from scipy import stats

POLICY = ['gain','freq','narrow','fixed_width','learn','fixed','linear']
MAIN = ['decline','take','freq','narrow','fixed_width','shuffle']
EXTRA = ['learn','fixed','linear']


def same(actual,want):
    if isinstance(want,dict):
        assert set(actual)==set(want)
        for k,r in want.items():
            same(actual[k],r)
    elif isinstance(want,str) or isinstance(want,list) and isinstance(want[0],str):
        assert actual==want
    elif want is None or isinstance(want,bool):
        assert actual is want
    else:
        np.testing.assert_allclose(actual,want,rtol=0,atol=1.e-10)


def read(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def costs(z):
    q = z['mac'].copy()
    q[...,0] += 10000
    assert np.all(q<=3400000) and np.all(q>0)
    assert np.all(q==q[:,0:1])
    per_step = (4*z['current']+z['old'])/5 + q/2000000000
    return dict(loss=per_step.mean(-1),current=z['current'].mean(-1),
                old=z['old'].mean(-1),mac=q.mean(-1))


def augment(x):
    return np.column_stack((x,np.ones(x.shape[0])))


def regress(x,y):
    # Explicit unpenalised intercept, penalised auxiliary rows and SVD.
    d = x.shape[1]
    matrix = np.vstack((augment(x),np.eye(d,d+1)*np.sqrt(8)))
    out = np.vstack((y,np.zeros((d,y.shape[1]))))
    return np.linalg.lstsq(matrix,out,rcond=None)[0]


def recover(train,test,z):
    same(z['test_ids'],test['seeds'])
    same(z['train_ids'],train['seeds'])
    same(z['seeds'],[150701,150702,150703,150704])
    for series in range(3):
        part = test['seeds'][16*series:16*(series+1)]
        same(part,[[2026122902+series,i,154101+series] for i in range(16)])
    for data in train,test:
        assert np.array_equal(data['x'][:,1],data['x'][:,4])
    decisions = np.empty((7,4,48,5),dtype=int)
    y = costs(train)['loss']
    for series in range(4):
        rows = np.arange(24)+24*series
        same(train['seeds'][rows],[[153001+series,i,154001+series] for i in range(24)])
        x = train['x'][rows].reshape(-1,14)
        goal = y[rows].reshape(-1,4)
        mu = np.average(x,axis=0)
        sigma = np.sqrt(np.mean((x-mu)**2,axis=0)).clip(1.e-9)
        same(z['center'][series],mu)
        same(z['scale'][series],sigma)
        w = np.random.default_rng(150701+series).standard_normal((14,32))/np.sqrt(14)
        same(z['w'][series],w)
        X = (x-mu)/sigma
        H = np.tanh(X @ w)
        tx = (test['x'].reshape(-1,14)-mu)/sigma
        th = np.tanh(tx @ w)
        diff = goal[:,[0]]-goal
        winner = (np.arange(4)[None,:]==goal.argmin(-1)[:,None]).astype(float)
        for j,(key,f,b,t) in enumerate([('gain',H,diff,th),('freq',H,winner,th),('linear',X,diff,tx)]):
            beta = regress(f,b)
            same(z[key][series],beta)
            same(z['scores'][series,j].reshape(-1,4),augment(t) @ beta)
        fixed = min(range(4),key=goal.sum(axis=0).__getitem__)
        extra = min(range(1,4),key=goal.sum(axis=0).__getitem__)
        same(z['fixed'][series],fixed)
        same(z['extra'][series],extra)
        # Re-evaluate the exact archived scores to respect tie conventions.
        for i,k in np.ndindex(48,5):
            g,h,l = z['scores'][series,:,i,k]
            decisions[:,series,i,k] = [max(range(4),key=g.__getitem__),
                max(range(4),key=h.__getitem__),max((0,extra),key=g.__getitem__),
                max(range(3),key=g.__getitem__),0,fixed,max(range(4),key=l.__getitem__)]
    np.testing.assert_array_equal(decisions[...,1],decisions[...,4])
    np.testing.assert_array_equal(z['decisions'],decisions)
    return decisions


def contrasts(values,names):
    rows = {}
    for key in names:
        a = values[key]
        assert a.shape==(48,)
        if np.ptp(a)==0:
            lo,hi,p = a[0],a[0],float(a[0]==0)
        else:
            result = stats.ttest_1samp(a,0)
            lo,hi = result.confidence_interval(.95)
            p = float(result.pvalue)
        rows[key] = dict(mean=a.mean(),p=p,low=lo,high=hi,paired=a,
                         by_series=[b.mean() for b in np.split(a,3)])
    order = sorted(rows,key=lambda key:rows[key]['p'])
    adjusted = np.maximum.accumulate([rows[k]['p']*(len(names)-i) for i,k in enumerate(order)])
    for key,val in zip(order,adjusted):
        q = rows[key]
        ok = q['low']>0 and val<=.05 and sum(m>0 for m in q['by_series'])>=2
        q.update(holm=min(1.,val),passed=bool(ok))
    return rows,all(row['passed'] for row in rows.values())


def rebuild(d,metrics):
    y = metrics['loss']
    # Direct table lookup, with all five contexts retained in the same row.
    matrix = {key:a[np.arange(48)[:,None],np.arange(5),d] for key,a in metrics.items()}
    risk = matrix['loss']
    choice = d[0]
    shuffled = []
    for order in permutations(range(5)):
        act = choice[:,:,list(order)]
        shuffled.append(y[np.arange(48)[:,None],np.arange(5),act].mean(-1))
        m = metrics['mac'][np.arange(48)[:,None],np.arange(5),act]
        np.testing.assert_allclose(m.sum(-1),matrix['mac'][0].sum(-1),rtol=0,atol=1.e-8)
    expected = np.mean(shuffled,axis=(0,1))
    alt = y[...,1:].min(-1)
    rejected = alt-y[...,0] > 1.e-10
    useful = y[...,0]-alt > 1.e-10
    different = sum(any(len(set(mode[i]))>1 for mode in choice) for i in range(48))
    coverage = dict(mixed=different,neutral=int((~(rejected|useful)).sum()))
    effect = {'shuffle':expected-risk[0].mean(axis=(0,2))}
    for key,mask,good in [('decline',rejected,choice==0),('take',useful,y[...,0]-risk[0]>1.e-10)]:
        n = int(mask.sum())
        hits = np.where(mask,good,False).sum(-1)
        effect[key] = (hits.sum(0)-2*mask.sum(-1))/20
        series = [int(a.sum()) for a in np.split(mask,3)]
        lines = int(mask.any(1).sum())
        coverage[key] = dict(total=n,hits=hits.sum(-1),by_series=series,lines=lines,
                             fraction=float(hits.sum()/(n*4)) if n else None,
                             covered=n>=30 and lines>=12 and min(series)>=4)
    policies = {}
    for j,key in enumerate(POLICY):
        row = {tag:a[j].mean() for tag,a in matrix.items()}
        row.update(regret=risk[j].mean()-y.min(-1).mean(),
                   counts=[int((d[j]==k).sum()) for k in range(4)],
                   by_context=risk[j].mean(axis=(0,1)),by_readout=risk[j].mean(axis=(1,2)))
        policies[key] = row
        effect[key] = (risk[j]-risk[0]).mean(axis=(0,2))
    one,passed = contrasts(effect,MAIN)
    two,extra = contrasts(effect,EXTRA)
    primary = passed and coverage['take']['covered'] and coverage['decline']['covered'] and different>=12
    guard = bool(matrix['old'][0].mean()<=1.05*matrix['old'][4].mean())
    common = np.min(y[:,1]+y[:,4],axis=1).mean()/2
    separate = (y[:,1].min(1)+y[:,4].min(1)).mean()/2
    twins = dict(common=common,separate=separate,gap=common-separate,
                 different_winner=int((y[:,1].argmin(-1)!=y[:,4].argmin(-1)).sum()))
    return dict(primary=bool(primary),practical=bool(primary and extra and guard),guard=guard,
                tests={**one,**two},coverage=coverage,policies=policies,shuffle=expected.mean(),
                twins=twins,oracle=y.min(-1).mean(),order=POLICY,
                actions=['learn','memory','experience','grow'],main=MAIN,extra=EXTRA)


def audit(root,out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    root,out = Path(root),Path(out)
    train,test = read(root/'train.npz'),read(root/'test.npz')
    frozen = read(out/'frozen.npz')
    chosen = recover(train,test,frozen)
    metrics = costs(test)
    same(read(out/'outcomes.npz'),metrics)
    same(json.loads((out/'summary.json').read_text()),rebuild(chosen,metrics))
    return True


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('python3 -B audit15.py LIFE_RESULTS RESULTS')
    audit(*sys.argv[1:])
    print('PASS 4 independent fits, 12 readouts and 6720 decisions')
    print('PASS 120 permutations for every line and fit, 9 paired tests and both verdicts')
