"""Independent response checks, identical precommitments, and per-episode budget."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run60 import ROOT,STORE,SPLITS,B55,filehash,np,read,D,REPS,net
from score60 import load_cases


def observe(z,m,j):
    t = (np.arange(m)+.5)/m
    mask = np.tanh(np.outer(t,z[:8])+z[8:16])@z[16:32].reshape(8,2)+z[-2:]>0
    code = int(not mask.any(0).all())+2*int(mask[j].all())
    return code,mask[j]/np.maximum(1,mask.sum(0))


def main():
    count = 0
    for log,replay in [('fit','replay'),('execute','execute_replay')]:
        lines = (ROOT/f'audit/{log}.log').read_bytes()
        assert lines==(ROOT/f'audit/{replay}.log').read_bytes()
        for line in lines.decode().splitlines():
            name,n,sha = line.split()
            p = STORE/(name+'.zip')
            assert filehash(p)==sha and len(read(p)[1])==int(n)
            count += 1
    print('Archive digests and replay logs OK',count)
    cases = load_cases()
    assert not cases.duplicated(['seed','episode','branch']).any()
    train,validated,total = 0,0,0
    checks = []
    for seed,split in SPLITS.items():
        path = STORE/f"{'train' if split=='train' else 'plan'}_{seed}.zip"
        meta,d = read(path)
        assert meta['parent']==filehash(B55/f'artifacts/recovery_{seed}.zip')
        assert len(d['idx'])==len(d['ids'])*REPS
        if split=='train':
            for i,action in enumerate(d['action']):
                code,res = observe(d['weights'][d['active'][i]],*d['requests'][i,action])
                assert d['code'][i]==code
                np.testing.assert_allclose(res,d['responses'][i,-1],atol=1.e-14)
                train += 1
            continue
        assert not {'code','active','responses','action','requests'}.intersection(d)
        h,f = read(STORE/f'final_{seed}.zip')
        assert h['models']==filehash(STORE/'models.zip') and h['plans']==filehash(path)
        assert len(d['ids'])>1 and (f['change_active']!=d['idx']).all()
        eq = np.testing.assert_array_equal
        eq(f['stable_active'],d['idx'])
        eq(f['partial_active'],d['idx'])
        eq(f['stable_requests'],f['partial_requests'])
        eq(f['stable_keep'],f['change_keep'])
        eq(f['stable_revise'],f['change_counter'])
        eq(f['change_revise'],f['stable_counter'])
        eq(f['partial_counter'],f['partial_blind'])
        eq(f['stable_current'],f['partial_current'])
        for branch in net.HISTORIES:
            table = cases[(cases.seed==seed)&(cases.branch==branch)].sort_values('episode')
            req = f[branch+'_requests']
            n = len(req)
            eq(table.episode,np.arange(n))
            eq(table.intent,d[('partial_' if branch=='partial' else '')+'intent'])
            eq(net.select(f[branch+'_p'],req[:,:,0]>=0),table.revise)
            codes = np.full((n,3),-1)
            for i in range(n):
                z = d['weights'][f[branch+'_active'][i]]
                seen = set(D[np.unpackbits(d['seen'][i])[:len(D)].astype(bool)])
                old = d['old'][i]
                for a,(m,j) in enumerate(req[i]):
                    if m<0:
                        continue
                    assert 0<=j<m
                    near = min(abs(int(v)-int(m)) for v in old)<=d['radius'][i]
                    assert (not near,near and m not in seen,m in seen)[a]
                    codes[i,a] = observe(z,m,j)[0]
                    validated += 1
            eq(codes,table[['R_code','S_code','V_code']])
            for tag in net.ARMS:
                action = f[branch+'_'+tag]
                eq(action,table[tag])
                chosen = codes[np.arange(n),action]
                assert (chosen>=0).all()
                eq(chosen>0,table[tag+'_hit'])
                # Exactly one update, one reservation and one input triplet.
                checks.append(dict(seed=seed,branch=branch,arm=tag,episodes=n,
                     updates=n,reservations=len(action),trials=len(chosen),
                     tenths=n+len(action)+len(chosen)))
            total += n
    assert total==len(cases)
    assert train==read(STORE/'models.zip')[0]['n']
    budget = pd.DataFrame(checks)
    assert (budget.tenths==budget.episodes*3).all()
    budget.to_csv(ROOT/'results/budget.csv',index=False)
    print('Training outcomes',train,'test histories',total,'external candidate outcomes',validated)
    print('Counterfactual swap, identical plans and physical budget per policy OK',total*3,'tenths')


if __name__=='__main__':
    main()
