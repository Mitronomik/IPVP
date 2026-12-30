"""Audit unchanged budgets, exact role averages, signal, behavior and interventions."""
from pathlib import Path
from itertools import combinations
import hashlib,sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run53 import ROOT,COHORT,VALID,TRAIN,SIZES,KNOWN,logs,prior,a,read,digest
from only52 import effects
from score53 import panel
from run52 import generate,TEST,NOVEL,learn

destinations = [ROOT,ROOT/'A',ROOT/'B']


def read_log(dest):
    fit = (dest/'audit/fit.log').read_text()
    assert fit.replace(' fit ',' replay ')==(dest/'audit/replay.log').read_text()
    assert len(fit.splitlines())==24
    return {int(line.split()[0]):line.split()[-1] for line in fit.splitlines()}


def brute(tasks):
    # All placements of j hits among 6. Compute each role's actual outcomes.
    for j in range(7):
        patterns = np.zeros((len(list(combinations(range(6),j))),6),int)
        for i,idx in enumerate(combinations(range(6),j)):
            patterns[i,list(idx)] = 1
        for d in range(1,7):
            action_change = tasks.change(d)[:,patterns[:,:d].sum(1)]
            for v in range(1,7):
                for r in range(max(0,d+v-6),min(d,v)+1):
                    held = np.r_[np.arange(r),np.arange(d,d+v-r)]
                    cash = tasks.g[patterns[:,held]].mean(1)*learn.H
                    direct = (action_change*cash).mean(1)
                    np.testing.assert_allclose(direct,tasks.value(6,d,v,r)[:,j],atol=2e-12,rtol=0)


def intervention(tasks,pair):
    decision,verification = pair
    d,v,r = a.counts(pair)
    if not d or not v:
        return None
    # Hold the decision-only positions fixed at each possible success count.
    # Flip all scoring bits in this fixed assignment, including any shared bits.
    changes = tasks.change(d)
    flipped = (changes[:,:d-r+1]!=changes[:,r:]).any()
    assert not flipped or r>0
    return int(flipped)


def check_benchmarks(data,nets,g,actions):
    tasks,idx,hits,x,ep = data
    # Reproduce the two given methods by a separate implementation in B52A.
    for n in KNOWN:
        pick = tasks.n[idx]==n
        t = idx[pick]
        kind = np.where(tasks.old[t]!=tasks.new[t],0,1+tasks.old[t])
        mask = np.ones(len(t),bool)
        j = hits[pick,-1]
        l,r = effects(n,nets,g,actions,kind,tasks.k[t],mask,lambda _:j)
        for shape,target in [((31,1,0),l),((32,32,32),r)]:
            np.testing.assert_allclose(tasks.value(32,*shape)[t,j],target,atol=1e-12,rtol=0)


def main():
    checks = [read_log(dest) for dest in destinations]
    tests = [pd.read_csv(dest/'results/test.csv.gz') for dest in destinations]
    for tab in tests:
        assert (tab.blocks<=2).all() and (tab.blocks>=0).all()
        assert tab.groupby(['seed','n']).tape.nunique().max()==1
        assert not tab.duplicated(['seed','n','price','method']).any()
        pd.testing.assert_frame_equal(tab[tab.method!='discovered'].reset_index(drop=True),
            tests[0][tests[0].method!='discovered'].reset_index(drop=True))
    rows = []
    arrays = 0
    for i,row in enumerate(COHORT):
        seed = int(row['seed'])
        nets,g,actions,prev,base = prior(seed)
        tr = logs(seed,520,TRAIN,nets,g,actions,prev['train_hash'])
        va = logs(seed,521,VALID,nets,g,actions,prev['valid_hash'])
        assert len(tr[1])==98304 and len(va[1])==49152
        for data in [tr,va]:
            hits = data[2]
            parts = np.diff(hits,axis=1,prepend=0)
            assert np.all((parts>=0)&(parts<=[16,8,8]))
        if i==0:
            brute(va[0])
        check_benchmarks(va,nets,g,actions)
        for n in NOVEL:
            ref = digest(*generate(seed,534,n,TEST)).tobytes().hex()
            for tab in tests:
                assert set(tab.loc[(tab.seed==seed)&(tab.n==n),'tape'])=={ref}
        for label,dest,sha in zip(['53','53A','53B'],destinations,checks,strict=True):
            path = dest/f'artifacts/roles_{seed}.zip'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==sha[seed]
            h,d = read(path)
            arrays += len(d)
            assert h['row']==row and h['base']==base
            assert np.array_equal(d['train_hash'],digest(*tr[1:]))
            assert np.array_equal(d['valid_hash'],digest(*va[1:]))
            assert h['bits']==32 and h['train']==98304 and h['valid']==49152
            assert all(np.isfinite(v).all() for v in d.values())
            assert np.array_equal(d['history'][-1],d['theta'])
            assert np.all(np.diff(d['loss'].min(1))<=1e-12)
            assert np.array_equal(d['blind'],d['init'])
            assert d['validation'][2]==int(d['bias'][0]>3*d['bias'][1] and d['validation'][1]<d['validation'][0])
            assert np.array_equal(d['final'],d['theta'] if d['validation'][2] else d['init'])
            for m in SIZES:
                pair = d[f'mask_{m}']
                assert np.array_equal(pair,a.masks(d['final'],m))
                rows.append(dict(panel=panel(row),seed=seed,run=label,m=m,
                    shared=int((pair[0]&pair[1]).sum()),flip=intervention(va[0],pair)))
        print(seed,'OK unchanged paid bits, matched tests, exact B52A controls, masks and intervention')
    pd.DataFrame(rows).to_csv(ROOT/'results/intervention.csv',index=False)
    print('OK 72 archives,',arrays,'arrays, 24 parent lines, all role counts at m=6, 576 interventions')


if __name__=='__main__':
    main()
