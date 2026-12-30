"""Evaluate saved choices only after fitting. Paired inference over 13 lines."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from heldout54 import ROOT,DEST,MAIN,REPS,a,c,read,hashlib,permute


def evaluate(seed,rows):
    parent = ROOT/f'artifacts/goal_{seed}.zip'
    _,d = read(parent)
    h,r = read(DEST/f'artifacts/transfer_{seed}.zip')
    assert h['base']==hashlib.sha256(parent.read_bytes()).hexdigest()
    assert np.array_equal(r['keep'],d['examples'][:,3]>0)
    lengths = d['examples'][r['keep'],0]
    probes = d['probes']
    np.testing.assert_array_equal(r['tests'][:,:2],probes[:,:2])
    np.testing.assert_allclose(r['x'][:,0],probes[:,2],rtol=0,atol=1e-14)
    assert (r['tests'][:,3]==0).all() and (r['tests'][:,2]==1).all()
    for rep in range(REPS+1):
        order = r[f'order_{rep}']
        assert np.array_equal(order,permute(seed,lengths,rep))
        assert np.array_equal(lengths[order],lengths)
        assert np.array_equal(np.sort(order),np.arange(len(lengths)))
        for j in (0,1):
            prefix = f'r{rep}_w{j}_'
            model = {k.removeprefix(prefix):v for k,v in r.items() if k.startswith(prefix)}
            assert np.array_equal(model['init'],d['full_model_init'])
            np.testing.assert_array_equal(c.utility(model,r['x']),model['scores'])
            for pos,m in enumerate(a.PREFIX):
                ii = np.flatnonzero(probes[:,0]==m)
                assert model['chosen'][pos]==ii[model['scores'][ii].argmax()]
    for pos,m in enumerate(a.PREFIX):
        ii = np.flatnonzero(probes[:,0]==m)
        for j,world in enumerate(('full','short')):
            specs = [('own',0,r[f'r0_w{j}_chosen'][pos]),
                     ('swapped',0,r[f'r0_w{1-j}_chosen'][pos]),
                     ('old',0,ii[probes[ii,2].argmin()]),('min',0,ii[0]),('max',0,ii[-1])]
            specs.extend(('shuffle',k,r[f'r{k}_w{j}_chosen'][pos]) for k in range(1,REPS+1))
            for tag,k,i in specs:
                rows.append(dict(seed=seed,m=m,world=world,method=tag,rep=k,
                   retained=h['retained'],d=int(probes[i,1]),pay=probes[i,3+j]))


def main():
    rows = []
    for seed in MAIN:
        evaluate(seed,rows)
    out = DEST/'results'
    raw = pd.DataFrame(rows)
    raw.to_csv(out/'choices.csv',index=False)
    grouped = raw.groupby(['seed','method','world','m'])[['pay','d']].mean()
    by = grouped.groupby(['method','world']).mean()
    by.to_csv(out/'worlds.csv')
    line = grouped.pay.groupby(['seed','method']).mean().unstack()
    for tag in ('swapped','shuffle','min','max','old'):
        line['vs_'+tag] = line.own-line[tag]
    line['passed'] = ((line.vs_shuffle>0)&(line.vs_swapped>0)).astype(int)
    line.to_csv(out/'lines.csv')
    avg = line.drop(columns='passed').mean()
    w = line.drop(columns='passed').sem()*student.ppf(.975,len(line)-1)
    ci = pd.DataFrame(dict(mean=avg,lower=avg-w,upper=avg+w))
    ci.to_csv(out/'intervals.csv')
    print(by.to_string())
    print(ci.to_string())
    print('passed',line.passed.sum(),'of',len(line))


if __name__=='__main__':
    main()
