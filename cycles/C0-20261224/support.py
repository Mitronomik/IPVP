"""Reachability only. Never query a decision from a mixed state."""
import sys,csv,zipfile,json,io
import numpy as np
from pathlib import Path
from itertools import product,permutations
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'B-20261224-02'/'src'))
from three import Agent
from transfer import cases

def table(net,b,s,A,o):
    h=net.before(b,s,A,o)[1]
    assert np.isfinite(h).all() and h.dtype==np.float32
    return h.reshape(len(b),-1)
def analyze(net,role,meta):
    inp=list(product(range(2),range(3),range(3,6),product(range(2),repeat=3)))
    b,s,o,A=map(np.array,zip(*inp))
    h=table(net,b,s,A,o).reshape(18,8,-1)
    A=A.reshape(18,8,3)
    d=(A!=b.reshape(18,8,1)).sum(-1)
    masks=[('unit',i,i+1) for i in range(h.shape[-1])]
    w=16 if net.split else 8
    masks+=[('group',i,i+w) for i in range(0,h.shape[-1],w)]
    for count in (1,2):
        pairs=[(j,a,c) for j in range(18) for a,c in permutations(np.flatnonzero(d[j]==count),2)]
        j,a,c=np.array(pairs).T
        x=h[j,a];y=h[j,c];pool=h[j]
        assert len(pairs)==108 and np.all(np.sum(A[j,a]!=A[j,c],1)==2)
        assert np.all(np.any(x!=y,axis=1))
        assert np.all(np.any(np.all(pool==x[:,None],2),1))
        assert np.all(np.any(np.all(pool==y[:,None],2),1))
        for button in range(3):
            edited=A[j,a].copy()
            edited[:,button]^=1
            id2=edited@np.array([4,2,1])
            assert (d[j,id2]!=count).all()
            assert np.array_equal(A[j,id2],edited)
            assert np.all(np.any(np.all(pool==h[j,id2,None,:],2),1))
        for kind,lo,hi in masks:
            z=x.copy();z[:,lo:hi]=y[:,lo:hi]
            src=(x==z).all(1);donor=(y==z).all(1)
            match=(pool==z[:,None]).all(2)
            changed=np.ones(len(x),bool)
            if net.split:
                k=lo//16
                changed=A[j,a,k]!=A[j,c,k]
                assert np.all(src[~changed])
                if kind=='group':assert match[np.arange(len(x)),a^(changed.astype(int)*(4>>k))].all()
            valid=match.any(1)&~src&~donor&changed
            n=int(changed.sum());cover=valid.sum()/n
            yield [meta['kind'],role,meta['index'],count,kind,lo,hi,n,len(x)-n,
                   int((src&changed).sum()),int((donor&changed).sum()),int(valid.sum()),
                   int((~match.any(1)&changed).sum()),cover,
                   'SUPPORTED' if valid.sum()>=60 and cover>=.90 else 'INSUFFICIENT_COVERAGE']

def run():
    header='architecture role index D partition start stop candidates unchanged_control source donor supported unsupported fraction status'.split()
    rows=[]
    for f in sorted(Path('../B-20261224-02/artifacts').glob('x*.zip')):
        with zipfile.ZipFile(f) as z:
            m=json.loads(z.read('metadata.json'))
            for role in ['active','observer']:
                net=Agent(m['seed'],m['kind'])
                def arr(k):return np.load(io.BytesIO(z.read(role+'/'+k+'.npy')),allow_pickle=False)
                net.p={k:arr('weights/'+k) for k in net.p}
                assert np.array_equal(table(net,*cases(2)),arr('test/h').reshape(54,-1))
                rows.extend(analyze(net,role,m))
    assert len(rows)==1380
    with open('support-X.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerows([header]+rows)
if __name__=='__main__':run()
