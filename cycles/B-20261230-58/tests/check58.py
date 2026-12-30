"""Recompute masks directly and verify the plans, feedback, controls and saved scores."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run58 import ROOT,COHORT,read,filehash,B55,B57,policy,np,D
from score58 import ACTIONS,ARMS


def probe(z,m,j):
    x = (np.arange(m)+.5)/m
    mask = np.tanh(np.outer(x,z[:8])+z[8:16])@z[16:32].reshape(8,2)+z[-2:]>0
    return int(not mask.any(0).all())+2*int(mask[j].all()),mask[j]/np.maximum(mask.sum(0),1)


def check(root):
    assert (root/'audit/fit.log').read_bytes()==(root/'audit/replay.log').read_bytes()
    df = pd.read_csv(root/'results/cases.csv.gz',float_precision='round_trip').set_index(['split','seed','index','rep'])
    assert df.index.is_unique
    count = train = 0
    netfile = ROOT/'artifacts/policy.zip'
    meta,net = read(netfile)
    for line in (root/'audit/fit.log').read_text().splitlines():
        name,n,sha = line.split()
        path = root/'artifacts'/(name if name.endswith('.zip') else name+'.zip')
        assert filehash(path)==sha
        h,d = read(path)
        assert len(d)==int(n)
        if name=='policy':
            continue
        seed = h['seed']
        assert filehash(B55/f'artifacts/recovery_{seed}.zip')==h['base']
        assert h['train']==(COHORT[seed]=='train')
        if root!=ROOT:
            assert h['net']==filehash(netfile)
            for w in d['weights']:
                assert all(not probe(w,8,j)[0] for j in range(8))
        if h['archive']:
            src = B57/f'A/artifacts/generator_{seed}.zip'
            assert filehash(src)==h['origin']
            _,prior = read(src)
            np.testing.assert_array_equal(prior['indices'][prior['learned_requests'][:,0,0]<0],d['index'])
        by = dict(zip(d['ids'],d['weights']))
        if not h['train']:
            assert not {'feedback','explore'}.intersection(d)
            for tag in ('learned','shuffled'):
                p,a = policy.decide(d['x'],d['requests'],{k:net[tag+'_'+k] for k in ('w','b','u','c')})
                np.testing.assert_array_equal(d[tag],np.where(d['silent'],a,-1))
                np.testing.assert_array_equal(d[tag+'_prob'],p)
        else:
            assert not (d['feedback'][~d['silent']]!=-1).any()
        for i in np.flatnonzero(d['silent']):
            k = d['index'][i]
            z = by[k]
            if h['train']:
                code,_ = probe(z,*d['requests'][i,d['explore'][i]])
                assert int(code>0)==d['feedback'][i]
                train += 1
                continue
            row = df.loc[('archive' if h['archive'] else 'test',seed,k,d['rep'][i])]
            count += 1
            old = d['old'][i]
            seen = set(D[np.unpackbits(d['seen'][i])[:len(D)].astype(bool)])
            assert set(old)<=seen and len(set(old))==21
            outcomes = dict(stop=0)
            for j,(m,pos) in enumerate(d['requests'][i]):
                tag = ACTIONS[j]
                assert row[tag+'_m']==m and row[tag+'_j']==pos
                outcomes[tag] = 0
                if m<0:
                    continue
                assert 0<=pos<m
                dist = min(abs(old-m))
                assert (dist>d['radius'][i],dist<=d['radius'][i] and m not in seen,m in seen)[j]
                bound = 56 if j==0 else d['radius'][i]
                prog = policy.actuator(old,m,bound)
                lengths = policy.generate(prog,old,bound)
                assert set(lengths)==(set(old)-{row[tag+'_src']})|{m}
                code,v = probe(z,m,pos)
                assert row[tag+'_code']==code
                assert max(abs(v-[row[tag+'_d'],row[tag+'_v']]))<1e-12
                outcomes[tag] = int(code>0)
            assert row.possible==max(outcomes.values())
            for tag in ARMS:
                action = row[tag+'_action']
                if tag in d:
                    assert ACTIONS[d[tag][i]]==action
                assert row[tag+'_hit']==outcomes[action]
    assert count==len(df)
    if root==ROOT:
        assert train==meta['episodes']
    print(root.name,'feedback',train,'evaluations',count,'independent probes, weights, actions and hashes OK')


if __name__=='__main__':
    check(ROOT)
    check(ROOT/'A')
