"""Cross-check archived choices, per-bit behavior, test isolation and controls."""
from pathlib import Path
import sys,hashlib
from itertools import combinations
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run56 import ROOT,B55,SEEDS,ag,read,parents,digest,profile,load,test,a
from score56 import ALL,ODD,original,chance
from score55 import NOVEL,generate,SIZE
from transfer56 import A,SEEDS_A,SIZES,METHODS,panel


def archives(root,prefix,seeds):
    fit = (root/'audit/fit.log').read_text()
    assert fit.replace(' fit ',' replay ')==(root/'audit/replay.log').read_text()
    total = 0
    for seed,line in zip(seeds,fit.splitlines(),strict=True):
        fields = line.split()
        path = root/f'artifacts/{prefix}_{seed}.zip'
        assert int(fields[0])==seed and hashlib.sha256(path.read_bytes()).hexdigest()==fields[-1]
        _,d = read(path)
        assert len(d)==int(fields[-3]) and all(np.isfinite(v).all() for v in d.values())
        total += len(d)
    print(prefix,len(seeds),'archives',total,'arrays',flush=True)


def check(seed,lines):
    h,d = read(ROOT/f'artifacts/tester_{seed}.zip')
    start,base = load(seed)
    donor,source = load(SEEDS[(SEEDS.index(seed)+1)%len(SEEDS)])
    assert np.array_equal(start,d['start']) and h['base']==base and h['source']==source
    _,_,tr,va = parents(seed)
    assert h['blocks']==[98304,49152] and h['bits']==32
    assert np.array_equal(d['train_hash'],digest(*tr[1:]))
    assert np.array_equal(d['valid_hash'],digest(*va[1:]))
    pool = ag.trials(seed,start)
    np.testing.assert_array_equal(digest(pool),d['pool_hash'])
    src,weights = original(seed)
    np.testing.assert_array_equal(weights['base'],start)
    probs = []
    for m in ag.OPEN:
        # Count actual failures under every possible pulse.
        probs.append(sum(test(start,m,i)[0]>0 for i in range(m))/m)
    theoretical = np.mean([1-np.prod(1-np.array(p)) for p in combinations(probs,ag.LIMIT)])
    np.testing.assert_allclose(theoretical,chance(probs),atol=1.e-12)
    np.testing.assert_allclose(theoretical,lines.loc[seed,'random_hit'].values,atol=1.e-12)
    for arm in ag.ARMS:
        now = start
        previous = {}
        log = d[arm+'_log']
        assert len(log)<=ag.LIMIT
        for i in range(ag.LIMIT):
            if arm!='random':
                obs = d[arm+f'_profile_{i}']
                np.testing.assert_array_equal(obs,profile(donor if arm=='foreign' else now))
                if arm!='linear':
                    z = ag.basis(ag.X,d['hidden'])
                    coef = d[arm+f'_beta_{i}']
                    err = z @ coef - obs/d[arm+f'_scale_{i}']
                    assert np.max(np.abs(z.T @ err / len(z)+ag.RIDGE*coef))<1.e-10
                forecasts = d[arm+f'_forecast_{i}']
                assert set(forecasts[:,0])==set(ag.OPEN)
                proposed = ag.choose(forecasts,previous)
                if i==len(log):
                    assert proposed is None
                    break
            else:
                proposed = ag.draw(seed)[i]
            row = log[i]
            m,j,failure,choice = map(int,row[1:5])
            assert (m,j)==proposed and m in ag.OPEN and 0<=j<m and m not in previous
            previous[m] = j
            pair = a.masks(now,m)
            assert failure==int(not pair.any(1).all())+2*int(pair[:,j].all())
            np.testing.assert_allclose(row[11:13],pair[:,j]/np.maximum(pair.sum(1),1))
            if choice>=0:
                assert failure
                now = pool[choice]
                for size,pos in previous.items():
                    assert test(now,size,pos)[0]==0
            for n in ag.OLD:
                ref = a.masks(now,n)
                assert ref.any(1).all() and not ref.all(0).any()
        np.testing.assert_array_equal(d[arm+'_final'],now)
        if arm+'_gate_validation' in d:
            base_archive,key = src['base']
            if a.counts(a.masks(now,32))==a.counts(a.masks(start,32)):
                for p in ('u','b','v','d','w','e','validation'):
                    np.testing.assert_array_equal(d[arm+'_gate_'+p],base_archive[key+'_'+p])
    return seed


def auxiliary():
    for seed in SEEDS_A:
        h,d = read(A/f'artifacts/panel_{seed}.zip')
        path = B55/f'artifacts/recovery_{seed}.zip'
        assert h['base']==hashlib.sha256(path.read_bytes()).hexdigest()
        _,source = read(path)
        assert list(panel(source['pool']))==d['indices'].tolist()
        np.testing.assert_array_equal(source['pool'][d['indices']],d['theta'])
        for q,theta in enumerate(d['theta']):
            for tag in METHODS:
                used = set()
                for m,j in d[tag+'_cases'][q]:
                    if m<0:
                        continue
                    assert m in SIZES and m not in used and j in range(m)
                    used.add(m)
                    mask = a.masks(theta,m)
                    code = test(theta,m,j)[0]
                    assert code==int(not mask.any(1).all())+2*int(mask[:,j].all())
    print('auxiliary selection and pulse responses OK')


if __name__=='__main__':
    archives(ROOT,'tester',SEEDS)
    archives(A,'panel',SEEDS_A)
    assert not set(SEEDS)&set(SEEDS_A)
    assert len(ALL)==len(set(ag.OLD+ag.OPEN+ag.LEGACY+ODD))==57
    lines = pd.read_csv(ROOT/'results/lines.csv',index_col='seed')
    for s in SEEDS:
        print(check(s,lines),'OK',flush=True)
    auxiliary()
    raw = pd.read_csv(ROOT/'results/test.csv.gz')
    assert not raw.duplicated(['seed','method','price','n']).any()
    assert raw.blocks.between(0,2).all() and len(raw)==len(SEEDS)*len(NOVEL)*3*6
    for (s,n),df in raw.groupby(['seed','n']):
        assert set(df.tape)=={digest(*generate(int(s),564,int(n),SIZE)).tobytes().hex()}
    print('matched external tape 564 and purchase budget OK')
