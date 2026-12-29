"""Recompute acquisition and audit what changes when future receipts are replaced."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run44 import (read,acquire,restore,offers,np,N,KINDS,COHORT,ROOT,PRICES)

def check(row):
    h,d=read(ROOT/('artifacts/dependence_'+row['seed']+'.zip'))
    assert h['row']==row and h['order']==KINDS and h['prices']==PRICES
    nets=restore(d)
    s=d['slot']
    assert np.all((s>=0)&(s<=1))
    for k in ('hist','both'):
        v=d[k]
        assert v.min()>=0 and np.all(v.sum(2)==16)
        assert np.array_equal(v,np.tile(v[:N],(3,1,1)))
    assert np.array_equal(s,np.tile(s[:N],3))
    for tag in ('matched','ordinary'):
        x={k[len(tag)+1:]:v for k,v in d.items() if k.startswith(tag+'_')}
        g=x['groups']
        m=x['mixed']
        assert np.all(g.sum(1)==m.sum(1))
        assert g.min()>=0 and g.max()<=48 and m.min()>=0 and m.max()<=48
        assert np.all(g[N:2*N]%48==0)
        if tag=='matched':
            assert np.all(g.sum(1)==144)
            assert np.all((g[2*N:]%48!=0).any(1))
            assert np.all(x['hidden'][:,0:2]==x['hidden'][0,:2])
            assert np.array_equal(x['hidden'][:,:5],np.tile(x['hidden'][:N,:5],(3,1)))
        future=offers(s,x['fresh'],x['replay'])
        for name in ('cheap','dear','hidden','absent'):
            log=x[name]
            b=x['reserve']
            c=PRICES[int(name=='dear')]
            potential=future if name!='absent' else np.column_stack([x['replay'],x['replay2']])
            hist=d['hist'] if name!='absent' else d['both']
            args=(nets,g,hist,b,c)
            assert np.array_equal(acquire(*args,potential,name!='hidden'),log)
            alt=acquire(*args,24-potential,name!='hidden')
            assert np.array_equal(alt[:,:5],log[:,:5])
            no=log[:,4]==0
            assert np.all(log[no,5]==-1) and np.all(log[no,0]==log[no,6])
            assert np.all(log[~no,5]==potential[np.flatnonzero(~no),log[~no,4].astype(int)-1])
            perm=acquire(nets,g[:,::-1],hist[:,::-1],b,c,potential[:,::-1],name!='hidden')
            assert np.array_equal(perm[:,0:2],log[:,0:2])
            assert np.array_equal(perm[:,2:4],log[:,3:1:-1])
    return row['seed']+' ok'

if __name__=='__main__':
    for row in COHORT:
        print(check(row),flush=True)
