"""No look-ahead: replace the content of all potential purchases and replay."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run43 import ROOT,read,restore,np,COHORT,NAMES,PRICES,SIZES,UNSEEN,trial

def check(row):
    h,d=read(ROOT/('artifacts/experience_'+row['seed']+'.zip'))
    assert h['row']==row and h['prices']==PRICES and h['policies']==NAMES
    for tag,sizes in [('main',SIZES),('transfer',UNSEEN),('matched',[4,256])]:
        k,n,p,b,extra,final=[d[tag+'_'+part] for part in ('k','n','p','b','extra','final')]
        assert sorted(set(n))==sizes and np.all((k>=0)&(k<=n)) and p.min()>0 and p.max()<1
        assert np.all((extra>=0)&(extra<=24)&(final>=0)&(final<=64))
        if tag=='matched':
            assert np.all(4*k==3*n) and (n==4).sum()==(n==256).sum()==1024
        for i,name in enumerate(NAMES):
            pair=restore(d,name)
            recorded=d[tag+'_'+name]
            for j,case in enumerate(h['matched_b'] if tag=='matched' else [None]):
                reserve=b if case is None else np.full(len(n),case)
                for l,cost in enumerate(PRICES):
                    c=np.full(len(n),cost)
                    expected=recorded[j,l]
                    requested=[]
                    def reveal(mask):
                        requested.append(mask.copy())
                        return extra[mask]
                    actual=trial(pair,bool(i),k,n,reserve,c,reveal)
                    assert np.array_equal(actual,expected)
                    assert len(requested)==1 and np.array_equal(requested[0],expected[:,2])
                    no=~requested[0]
                    assert np.array_equal(actual[no,0],actual[no,3])
                    for bit in (0,24):
                        other=trial(pair,bool(i),k,n,reserve,c,lambda mask:np.full(mask.sum(),bit))
                        assert np.array_equal(actual[:,:3],other[:,:3])
                    if tag=='matched' and i:
                        assert np.array_equal(expected[:1024,:3],expected[1024:,:3])
    return row['seed']+' ok'

if __name__=='__main__':
    for row in COHORT:
        print(check(row),flush=True)
