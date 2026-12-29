"""Reproduce the evidence chain, check causal access and enumerate all unseen tapes."""
import sys
import hashlib
from pathlib import Path
from math import comb
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run49 import ag,ROOT,N,TAGS,COHORT,CONDITIONS,archive,parent,read,restore,test_tape
from reference49 import true_gain

L = ag.LIMIT
bits = ((np.arange(2**L)[:,None]>>np.arange(L))&1).astype('int8')
j = bits.sum(1)
weights = np.array([1/((L+1)*comb(L,int(i))) for i in j])
assert np.isclose(weights.sum(),1)
p = (1+j)/(2+L)
exact = pd.read_csv(ROOT/'results/exact.csv')
assert len(exact)==24*2*(6*3+11)
assert (exact.optimal>=exact.net-1e-12).all()
assert (exact.optimal>=exact.fixed-1e-12).all()
assert (exact.fixed>=exact.immediate-1e-12).all()
assert not exact.duplicated(['seed','agent','k','n','h']).any()
fit = (ROOT/'audit/fit.log').read_text()
assert fit.replace(' fit ',' replay ')==(ROOT/'audit/replay.log').read_text()
assert len(fit.splitlines())==len(COHORT)==24
for row,line in zip(COHORT,fit.splitlines(),strict=True):
    seed = int(row['seed'])
    file = ROOT/f'artifacts/evidence_{seed}.zip'
    assert line.split()[0]==row['seed']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==line.split()[-1]
    h,d = read(file)
    gain,base = parent(seed)
    assert h['row']==row and h['base']==base and np.array_equal(d['gain'],gain)
    assert len(d)==41 and all(np.isfinite(a).all() for a in d.values())
    sig = hashlib.sha256()
    for x in archive(seed):
        sig.update(x.tobytes())
    assert sig.digest()==d['signature'].tobytes()
    for key,x in test_tape(seed).items():
        np.testing.assert_array_equal(x,d[key])
    g = true_gain(seed)
    for tag in TAGS:
        full = tag=='full'
        nets = restore(d,tag)
        trace = d[tag+'_trace']
        assert trace.shape==(len(CONDITIONS)*N,L+1)
        seen = np.zeros_like(d['answers'],bool)
        def request(ix,t):
            assert np.array_equal(ix,np.flatnonzero(trace[:,t]==2))
            seen[ix,t] = True
            return d['answers'][ix,t]
        a,f = ag.run(nets,gain,d['k'],d['n'],16,full,request)
        assert np.array_equal(seen,trace[:,:L]==2)
        assert np.array_equal(a,trace) and np.array_equal(f,d[tag+'_final'])
        # Complement the entire suffix at t. Action t must precede answer t.
        for t in (0,1,3,7):
            alt,_ = ag.run(nets,gain,d['k'],d['n'],16,full,
                           lambda ix,i:d['answers'][ix,i]^(i>=t))
            assert np.array_equal(a[:,:t+1],alt[:,:t+1])
        # Independently integrate by complete strings, including unused suffixes.
        empty = np.zeros(len(bits),'int32')
        act,pred = ag.run(nets,gain,empty,empty,16,full,lambda ix,i:bits[ix,i])
        use = (act==1).any(1)
        count = (act==2).sum(1)
        cash = use*16*(g[0]+p*(g[1]-g[0]))-ag.FEE*count
        mse = (pred-p)**2+p*(1-p)/(L+3)
        r = exact.query('seed==@seed and agent==@tag and n==0 and h==16').iloc[0]
        np.testing.assert_allclose(weights @ np.array([use,count,cash,mse]).T,
                                   [r.use,r.probes,r.net,r.after],rtol=0,atol=2e-8)
    print(seed,'OK inputs, parent, weights, paid prefixes, 4096 strings x 2')
print('OK 24 pairs, 984 arrays, 147456 matched series, 196608 full strings')
