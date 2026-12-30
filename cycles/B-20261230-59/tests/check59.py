"""Reconstruct choices, program budgets and all intervention outcomes."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run59 import ROOT,read,agent,source,filehash,np,D,policy,hidden,profile,SPLITS
from score59 import ARMS,PLANS


def probe(z,m,j):
    x = (np.arange(m)+.5)/m
    mask = np.tanh(np.outer(x,z[:8])+z[8:16])@z[16:32].reshape(8,2)+z[-2:]>0
    return int(not mask.any(0).all())+2*int(mask[j].all()),mask[j]/np.maximum(mask.sum(0),1)


def independent(old,limit,seen,neural,linear):
    regions = [[],[],[]]
    for i,m in enumerate(D):
        area = 2 if m in seen else int(np.min(abs(old-m))<=limit)
        regions[area].append(i)
    def pick(area,selection,pulse,k=0):
        indices = sorted(regions[area],key=lambda i:-selection[i,1])
        if len(indices)<=k:
            return -1,-1
        i = indices[k]
        return D[i],int(pulse[i,0])
    def solo(k):
        return [pick(a,t,t,k) for a,t in enumerate((neural,neural,linear))]
    return solo(0)+[pick(a,t,linear) for a in (0,1) for t in (linear,neural)]+solo(1)


def check():
    log = ROOT/'audit/fit.log'
    assert log.read_bytes()==(ROOT/'audit/replay.log').read_bytes()
    for line in log.read_text().splitlines():
        key,n,sha = line.split()
        path = ROOT/'artifacts'/(key+'.zip')
        assert filehash(path)==sha and len(read(path)[1])==int(n)
    print('Verified replay log and',len(log.read_text().splitlines()),'frozen archives',flush=True)
    records = pd.read_csv(ROOT/'results/cases.csv.gz')
    assert not records.duplicated(['group','seed','index','rep']).any()
    total = training = probes = 0
    for path in sorted((ROOT/'artifacts').glob('*_*.zip')):
        h,d = read(path)
        seed,g = h['seed'],h['group']
        assert filehash(source(seed,g))==h['parent']
        assert h['train']==(SPLITS[seed]=='train')
        base = d if g=='fresh' else read(source(seed,g))[1]
        ids = np.arange(len(d['rep'])) if g=='fresh' else np.flatnonzero(base['silent'])
        weights = dict(zip(base['ids'],base['weights']))
        cache,signals = {},{}
        if not h['train']:
            assert not {'code','responses','explore'}.intersection(d)
            part = records[(records.group==g)&(records.seed==seed)]
            np.testing.assert_array_equal(part['index'],d['index'])
            np.testing.assert_array_equal(part['rep'],d['rep'])
            values = part[list(PLANS)].to_numpy()
            valid = d['requests'][:,:7,0]>=0
            assert np.array_equal(d['learned'],agent.pick(d['learned_prob']-agent.PRICE[:7],valid))
            assert np.array_equal(d['reverse'],agent.REV[d['learned']])
            assert np.array_equal(agent.PRICE[d['learned']],agent.PRICE[d['reverse']])
            for arm in ARMS:
                np.testing.assert_array_equal(part[arm],d[arm])
                v = np.column_stack((values[:,:7],np.zeros(len(part))))[np.arange(len(part)),d[arm]]
                assert (v>=0).all()
                np.testing.assert_array_equal(part[arm+'_hit'],v>0)
        for i,r in enumerate(ids):
            k = d['index'][i]
            z = weights[k]
            req = d['requests'][i]
            if i%29==0:
                if k not in signals:
                    signals[k] = profile(z)
                signal = signals[k]
                keep = base['keep'][r]
                old,rad = base['old'][r],base['radius'][r]
                seen = set(D[np.unpackbits(base['seen'][r])[:len(D)].astype(bool)])
                n = policy.predict(signal,hidden(seed),keep if keep[0]>=0 else None)
                l = policy.predict(signal,hidden(seed),linear=True)
                np.testing.assert_array_equal(independent(old,rad,seen,n,l),req)
            if h['train']:
                code,res = probe(z,*req[d['explore'][i]])
                assert code==d['code'][i]
                np.testing.assert_allclose(res,d['responses'][i,-1],atol=1.e-14)
                training += 1
            else:
                for j,(m,pos) in enumerate(req):
                    if m<0:
                        assert values[i,j]==-1
                        continue
                    key = k,m,pos
                    if key not in cache:
                        cache[key] = probe(z,m,pos)[0]
                    assert cache[key]==values[i,j]
                    probes += 1
                total += 1
    assert total==len(records)
    assert training==read(ROOT/'artifacts/policy.zip')[0]['episodes']
    print('All sampled training responses',training,'all external decisions',total,'nonempty proposals',probes)
    print('Alternate ranking every 29th episode, equal reversal budgets, responses and decisions OK')


if __name__=='__main__':
    check()
