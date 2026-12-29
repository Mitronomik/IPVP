"""Check masking, histories and the law of visible outcomes."""
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run47 import ROOT,read,restore,ag,COHORT,PROFILES,STAR,S,T,Q
from run47a import offers
from reference47 import expected

for i,profiles in enumerate(PROFILES):
    for j,r in enumerate(profiles):
        parent = np.repeat(np.arange(len(r)*4),np.repeat(r,4))
        assert len(parent)==192 and (parent%4!=3).sum()==144
        eq = parent[:,None]==parent
        assert (eq.sum()-192)/(192*191)==Q[j]
        np.testing.assert_array_equal(np.sort(eq.sum(1)-1),np.sort(np.tile(STAR[i,j],4)))
assert not (set(STAR[0].ravel()) & set(STAR[1].ravel()))
for row in COHORT:
    h,d = read(ROOT/f"artifacts/method_{row['seed']}.zip")
    assert h['row']==row and all(np.isfinite(v).all() for v in d.values())
    nets = restore(d)
    table = ag.lookup(nets)
    a = d['trace']
    assert np.all(np.diff((a%4==0).astype(int),axis=2)>=0)
    assert np.array_equal(np.bincount(d['live']),[0,0,S//2,S//2])
    before = np.arange(T)<d['cut'][:,None]
    for key in 'pkyab':
        assert np.array_equal(d[key+'0'][before],d[key+'1'][before])
    for tr in a[1:]:
        assert np.array_equal(tr[before],a[0][before])
    b = offers(d)
    shown = b.reshape(3,S,T,3)[[0,1,1,2]]
    assert np.array_equal(shown[:,:,:,0],np.broadcast_to(d['pair'],a.shape))
    received = np.zeros(a.shape,int)
    idx = np.nonzero(a%4)
    received[idx] = shown[(*idx,a[idx]%4-1)]
    assert np.array_equal(table[a%4,received],a//4)
    # The only public receipt reader asserts paid indices and their selected arm.
    # After an early prefix adjudicate replay on the real complete stream.
    trace = a.reshape(-1,T)
    receipts = received.reshape(-1,T)
    def inspect(t,ix,arm):
        assert np.array_equal(ix,np.flatnonzero(trace[:,t]%4))
        assert np.array_equal(arm,trace[ix,t]%4)
        return receipts[ix,t]
    outcomes = np.concatenate([d['y0'],d['y1'],d['y1'],d['y1']])
    def settle(t,arms,buy):
        assert np.array_equal(arms+4*buy,trace[:,t])
        f = outcomes[:,t].copy()
        ix = np.flatnonzero(arms[2*S:3*S]==1)
        f[2*S+ix] = d['y0'][ix,t]
        return f
    assert np.array_equal(ag.play(nets,len(trace),T,inspect,settle),trace)
    _,p = expected(table,False)
    assert p[0,1]==p[1,1] and p[0,3]==p[1,3]
    assert np.any(a[1]!=a[2])
    print(row['seed'],'OK',flush=True)
print('24 OK: exact row enumeration, treatment prefixes, selected-only replay, absorbing skips, old feedback intervention')
