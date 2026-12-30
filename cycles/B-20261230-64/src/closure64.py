"""Post-hoc exhaustive audit of the selected discrete merger, including its compact export."""
from train64 import ROOT,RUNS,load,read,STORE,np,BIND
from runtime64 import Memory
import itertools,json
import pandas as pd
OUT = ROOT/'results'


def pack(v,bits,size):
    return sum(int(a)<<(i*bits) for i,a in enumerate(np.ravel(v))).to_bytes(size,'little')


def step(e,q,b):
    # Independent reading of the raw environment specification.
    mode,x = divmod(e,18)
    src,x = divmod(x,6)
    wide,op = divmod(x,3)
    address = (src+int(mode and op==2))%3
    if (q-address)%3>wide:
        return b
    return 1-b if op==2 else op


def verify(k):
    emb,j,h = load(k)
    assert len(j)==4
    data = pack(BIND,1,14)+pack(emb,2,1)+pack(j,2,4)+pack(h,1,1)
    (OUT/f'rule_{k}.hex').write_text(data.hex()+'\n')
    mem = Memory(k)
    reachable = set(map(int,emb))
    while True:
        more = reachable|{int(j[a,b]) for a,b in itertools.product(reachable,repeat=2)}
        if more==reachable:
            break
        reachable = more
    codes = sorted(reachable)
    assert len(set(map(tuple,h[codes])))==4
    assert np.array_equal(h[emb],[[0,0],[1,1],[1,0],[0,1]])
    for a,b in itertools.product(codes,repeat=2):
        assert np.array_equal(h[j[a,b]],h[b,h[a]])
    for a,b,c in itertools.product(codes,repeat=3):
        assert j[j[a,b],c]==j[a,j[b,c]]
    for e,q,b in itertools.product(range(36),range(3),range(2)):
        assert mem.query(mem.event(e),q,b)==step(e,q,b)
    # Even direct, narrow primitives alone suffice to produce every packed state.
    primitives = [s*6+op for s in range(3) for op in range(3)]
    witnesses = {mem.event(e):[e] for e in primitives}
    while True:
        old = len(witnesses)
        for a,path in list(witnesses.items()):
            for e in primitives:
                witnesses.setdefault(mem.merge(a,mem.event(e)),path+[e])
        if len(witnesses)==old:
            break
    assert set(witnesses)==set(range(64))
    descriptors = set()
    for a,path in witnesses.items():
        assert mem.encode(path)==a
        descriptors.add(tuple(mem.query(a,q,b) for q in range(3) for b in range(2)))
        assert np.array_equal(h[[a%4,a//4%4,a//16]],np.array([[mem.query(a,q,b) for b in range(2)] for q in range(3)]))
    assert len(descriptors)==64
    for a,b in itertools.product(range(64),repeat=2):
        out = mem.merge(a,b)
        assert out==sum(int(j[a//(4**q)%4,b//(4**q)%4])*(4**q) for q in range(3))
        for q,x in itertools.product(range(3),range(2)):
            assert mem.query(out,q,x)==mem.query(b,q,mem.query(a,q,x))
    return dict(run=k,input_codes=emb.tolist(),decoding=h.tolist(),merge=j.tolist(),
                scalar_codes=codes,scalar_pairs=16,triples=64,raw_checks=216,
                reachable=len(witnesses),distinct_responses=len(descriptors),pairs=4096,
                compositions=4096*6,witnesses=witnesses)


if __name__=='__main__':
    rows = [verify(k) for k in RUNS]
    (OUT/'closure.json').write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
    for r in rows:
        print(r['run'],r['decoding'],'reachable',r['reachable'],'compositions',r['compositions'])
    sel = pd.read_csv(OUT/'selection.csv')
    print(sel.assign(passed=sel.hits==sel.n).groupby('k').passed.sum())
