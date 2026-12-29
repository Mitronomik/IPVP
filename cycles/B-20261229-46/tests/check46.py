"""Integrity, prefix causality, hidden continuations, collision laws, DP checks."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run46 import ROOT, COHORT, read, same, agent, restore, simulate, TRAIN, N, chance, SKEW, uneven
from reference46 import Q, SKEW_Q, M, T, B, solve, evaluate

assert len(set(row['seed'] for row in COHORT))==24
for q in (Q,SKEW_Q):
    for fee in agent.FEES:
        pi,v,f = solve(fee,q)
        assert v>=f.max()-1.e-12
        assert abs(evaluate(pi,fee,q)[3].mean()-v)<1.e-12
for copies in [[192//int(m)]*(int(m)//4) for m in M]+[uneven(int(m)) for m in M]+[SKEW]:
    parents = np.repeat(np.arange(len(copies)*4),np.repeat(copies,4))
    assert len(parents)==192 and (parents%4!=3).sum()==144
    assert ((parents[:,None]==parents).sum()-192)/(192*191)==chance(copies)
assert chance(SKEW)==Q[1]
for row in COHORT:
    seed = int(row['seed'])
    h,d = read(ROOT/f'artifacts/depth_{seed}.zip')
    assert h['row']==row and all(np.isfinite(v).all() for v in d.values())
    nets = restore(d)
    sim = simulate(seed,nets)
    same(sim,{k:d[k] for k in sim})
    assert np.array_equal(d['pair_free'][:N],d['pair_free'][N:])
    assert np.array_equal(d['swap'],d['free'][0,d['perm']])
    for t in range(T+1):
        assert d[f't{t}_counts'].sum()==TRAIN
        assert np.array_equal(d[f't{t}_act'],agent.actions(nets[t],t))
        assert np.array_equal(d[f't{t}_q'],agent.values(nets[t],t))
        fixed = d['fixed'][t]
        assert (fixed[:,:t]==2).all() and (fixed[:,t+1:]==-1).all()
        assert np.isin(fixed[:,t],[0,1]).all()
    for j,a in enumerate(d['free']):
        used = np.zeros_like(d['hits'],bool)
        def probe(ix,t):
            assert np.array_equal(ix,np.flatnonzero(a[:,t]==2))
            assert not used[ix,t].any()
            used[ix,t] = True
            return d['hits'][ix,t]
        b = agent.decide(nets,len(a),j,probe)
        assert np.array_equal(a,b) and np.array_equal(used,a[:,:T]==2)
        assert np.all(np.isin(a,[0,1]).sum(1)==1)
        for t in range(T):
            def altered(ix,s):
                r = d['hits'][ix,s]
                return r if s<t else (r+7)%(B+1)
            other = agent.decide(nets,len(a),j,altered)
            assert np.array_equal(other[:,:t+1],a[:,:t+1])
    print(seed,'OK',len(d),'arrays')
print('All panels passed: masked access, suffix interventions, trial replays, paired cases, DP and actual row enumeration')
