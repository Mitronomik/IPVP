"""Reconcile the four studies and replay the supplementary reliability intervention."""
from pathlib import Path
import sys
import json
import numpy as np
from followup import summarize, POLICY, WORLD

ROOT = Path(__file__).resolve().parent
eq = np.testing.assert_array_equal


def read(path):
    return json.loads(path.read_text())


def twin(d,panel,report,old,models,replay):
    with np.load(ROOT/'paired'/(panel+'.npz')) as file:
        paired = dict(file)
    eq(paired['seeds'],d['seeds'])
    eq(paired['bounds'],d['bounds'])
    eq(paired['modes'],POLICY)
    eq(paired['worlds'],WORLD)
    # Reconstruct the common random numbers within each ternary source
    # directly, without calling the simulation or training programs.
    seed,lo,hi = (221101,4,11) if panel=='test' else (221201,2,7)
    rng = np.random.default_rng(seed+80000)
    for _ in range(128):
        rng.integers(3)
        n = 0
        while n<48:
            n += rng.integers(lo,hi+1)
            rng.integers(1,3)
    a = rng.integers(11,16,128)
    b = rng.integers(29,35,128)
    eq(np.c_[a,b],d['bounds'])
    u = rng.random((128,48))
    rot = rng.integers(1,3,(128,48))
    early,late = np.arange(48)<a[:,None],np.arange(48)>=b[:,None]
    for w,high in enumerate([early|late,True,early]):
        honest = u<np.where(high,.9,.1)
        cue = (d['witness'][:,:-1]+rot[:,1:]*(~honest[:,1:]))%3
        eq(paired['cue'][:,w,1:],cue)
        eq(paired['cue'][:,w,0],-1)
    for name in ('route','action','J'):
        pos = [list(d['modes']).index(m) for m in POLICY]
        eq(paired[name][:,0],d[name][:,0][:,:,pos])
    for name in ('alarm','sigma','loc','proposal','loss','diag'):
        paired[name] = np.repeat(d[name][:,:1],3,axis=1)
    cue = paired['cue']
    paired['proposal'][...,1] = np.select((cue<0,cue==0),(-1,paired['loc']+1),default=6+cue)
    paired['width'] = d['width']
    count = replay(paired,old,models)
    if report!=summarize(paired):
        raise ValueError('Supplementary summary changed')
    print(panel,count,'paired sensitivity decisions checked')
    return {change:{mode:dict(empty=s['L']['empty'],unused_after=s['L']['unused_after'],
                        delta=s['delta'],low=s['low'],high=s['high'])
                    for mode,s in table.items()} for change,table in report.items()}


def collect(roots,previous):
    sys.path.insert(0,str(roots[0]))
    from replay22 import replay,load
    old = load(previous/'models.npz')
    models = load(roots[0]/'results/models.npz')
    paired = read(ROOT/'paired/summary.json')
    reports = [read(root/'results/summary.json') for root in roots]
    names = [s['id'] for s in read(ROOT/'studies.json')]
    checks = {}
    cohorts = {}
    for part in ('test','confirm'):
        life,route,time,depth = [s[part] for s in reports]
        d = load(roots[0]/('results/'+part+'.npz'))
        for k,r in route['policy'].items():
            np.testing.assert_allclose(r['J'],life['J'][k],rtol=0,atol=2.e-15)
        assert route['primary']==all(r['passed'] for r in route['main'].values())
        assert time['primary']==time['models']['full']['primary']
        assert depth['growth']['chosen']==depth['counts']['full'][2]
        assert depth['rollback']['chosen']==depth['counts']['full'][3]
        checks[part] = {n:{k:rep[part][k] for k in ('primary','practical')}
                        for n,rep in zip(names,reports,strict=True)}
        total = route['timing']['full']
        side = twin(d,part,paired[part],old,models,replay)
        cohorts[part] = dict(lines=len(d['seeds']),primary_ticks=int(d['route'][:,0,:,0].size),
            J=life['J'],relative_gain={k:1-life['J']['full']/life['J'][k] for k in ('short','threshold','paced')},
            all_route_forecast_mse=life['forecast_mse'],early_share=total['first_half']/total['n'],
            null_payments={k:float((d['route'][:,1,:,list(d['modes']).index(k)]>=2).sum(1).mean())
                           for k in ('full','legacy','threshold')},
            terminal=route['terminal']['full'],joint_threshold=route['terminal']['threshold']['joint'],
            memory_segments=time['segments'],memory_forecast_pass=sum(int(s['passed']) for s in time['models']['full']['main'].values()),
            memory_behavior_pass=sum(int(s['passed']) for s in time['models']['full']['controls'].values()),
            retention={k:time['retention'][k]['mean_useful'] for k in ('full','short','threshold')},
            depth_J=depth['J'],depth_rmse=depth['rmse'],growth=depth['growth'],rollback=depth['rollback'],
            source_sensitivity=side)
    studies = {k:all(row[k]['practical'] for row in checks.values()) for k in names}
    assert list(studies.values())==[r['passed'] for r in reports]
    return dict(passed=all(studies.values()),studies=studies,panels=checks,cohorts=cohorts)


if __name__=='__main__':
    if len(sys.argv)!=7 or not __debug__:
        raise SystemExit('python3 -B collect.py LIFE ROUTING TEMPORAL DEPTH LIFE21_RESULTS NEW_SUMMARY')
    result = collect(list(map(Path,sys.argv[1:5])),Path(sys.argv[5]))
    with Path(sys.argv[6]).open('x') as out:
        print(json.dumps(result,indent=2,allow_nan=False),file=out)
    print(result['studies'],'overall',result['passed'])
