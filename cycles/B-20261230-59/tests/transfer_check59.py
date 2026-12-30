"""Recompute probes without the scoring module and verify both policies' choices."""
from check59 import probe,independent
from transfer59 import A,source,ZERO,ORIGINAL
from run59 import np,policy,hidden,profile,agent,D,read,filehash
from score59 import ARMS,PLANS
import pandas as pd


def check():
    log = A/'audit/fit.log'
    assert log.read_bytes()==(A/'audit/replay.log').read_bytes()
    frame = pd.read_csv(A/'results/cases.csv.gz')
    assert not frame.duplicated(['seed','index','rep']).any()
    total = trained = available = 0
    for line in log.read_text().splitlines():
        key,n,sha = line.split()
        path = A/'artifacts'/(key+'.zip')
        h,d = read(path)
        assert filehash(path)==sha and len(d)==int(n)
        if key=='policy':
            continue
        seed = h['seed']
        original = source(seed,'fresh')
        assert h['parent']==filehash(original) and h['original']==filehash(ORIGINAL)
        prior = read(original)[1]
        np.testing.assert_array_equal(prior['weights'],d['weights'])
        np.testing.assert_array_equal(prior['ids'],d['ids'])
        by = dict(zip(d['ids'],d['weights']))
        cache = {}
        if not h['train']:
            assert not {'code','responses','explore'}.intersection(d)
            part = frame.loc[frame.seed==seed]
            values = part[list(PLANS)].to_numpy()
            valid = d['requests'][:,:7,0]>=0
            for col in ('index','rep','coarse','lag'):
                np.testing.assert_array_equal(d[col],part[col])
            for pre in ('','zero_'):
                p = d[pre+'learned_prob']
                np.testing.assert_array_equal(d[pre+'learned'],agent.pick(p-agent.PRICE[:7],valid))
                np.testing.assert_array_equal(d[pre+'reverse'],agent.REV[d[pre+'learned']])
            for tag in ARMS+['zero_'+t for t in ZERO]:
                np.testing.assert_array_equal(part[tag],d[tag])
                codes = np.column_stack((values[:,:7],np.zeros(len(part))))[np.arange(len(part)),d[tag]]
                assert (codes>=0).all()
                np.testing.assert_array_equal(codes>0,part[tag+'_hit'])
        for i,k in enumerate(d['index']):
            z = by[k]
            req = d['requests'][i]
            if i%17==0:
                signal = profile(z)
                keep = d['keep'][i]
                n = policy.predict(signal,hidden(seed),keep if keep[0]>=0 else None)
                l = policy.predict(signal,hidden(seed),linear=True)
                table = (n,l)[d['coarse'][i]]
                table[:,1] = [round(v/.02)*.02 for v in table[:,1]]
                if d['lag'][i]:
                    n[:,0] = np.where(n[:,0]==D-1,0,n[:,0]+1)
                s = np.unpackbits(d['seen'][i])[:len(D)].astype(bool)
                assert n[s,1].max()<=0
                expected = independent(d['old'][i],d['radius'][i],set(D[s]),n,l)
                np.testing.assert_array_equal(req,expected)
            if h['train']:
                code,res = probe(z,*req[d['explore'][i]])
                assert code==d['code'][i]
                np.testing.assert_allclose(res,d['responses'][i,-1],atol=1.e-14)
                trained += 1
            else:
                for j,(m,pos) in enumerate(req):
                    if m<0:
                        assert values[i,j]==-1
                        continue
                    key = k,m,pos
                    if key not in cache:
                        cache[key] = probe(z,m,pos)[0]
                    assert cache[key]==values[i,j]
                    available += 1
                total += 1
    assert total==len(frame) and trained==read(A/'artifacts/policy.zip')[0]['episodes']
    print('B59A replay, alternate ranking every 17th episode, both policies and outcome checks OK')
    print('training',trained,'decisions',total,'nonempty proposals',available)


if __name__=='__main__':
    check()
