"""Generate unseen matched challenges and bind initial choices."""
from fit22 import *
from values17 import objective,ratio
from fractions import Fraction as Q
import gzip,json
BLOCK=range(1201,1213)
WIDTH=(63,)
def previous():
    seen=excluded()
    for b in (1,2):
        for j in range(16):
            with np.load(prior_dir(20)/f'train{b}_{j:02}.npz') as u:
                seen.update(sig(x) for x in u['genes'].reshape(-1,7))
    for k,pr,bs in [(20,'screen',TEST),(21,'bank',range(601,613))]:
        for b in bs:
            with np.load(prior_dir(k)/f'{pr}{b}.npz') as u:
                seen.update(sig(x) for x in u['genes'].reshape(-1,7))
    for b in range(701,713):
        with np.load(prior_dir(22)/f"genes{b}.npz") as u:seen.update(sig(x) for x in u["x"].reshape(-1,7))
    for b in range(801,813):
        with np.load(prior_dir(23)/f"genes{b}.npz") as u:seen.update(sig(x) for x in u["x"].reshape(-1,7))
    for b in range(901,913):
        with np.load(prior_dir(24)/f"genes{b}.npz") as u:seen.update(sig(x) for x in u["x"].reshape(-1,7))
    for b in range(1001,1013):
        with np.load(prior_dir(25)/f"genes{b}.npz") as u:seen.update(sig(x) for x in u["x"].reshape(-1,7))
    for b in range(1101,1113):
        with np.load(prior_dir(26)/f"genes{b}.npz") as u:seen.update(sig(x) for x in u["x"].reshape(-1,7))
    return seen
def truth(b):
    with gzip.open(f'raw/values{b}.json.gz','rt') as f:
        return [[Q(*map(int,y)) for y in row] for row in json.load(f)]
def grids(b,v,j):
    neg=np.flatnonzero((j<0)&(v<0));pos=np.flatnonzero((j>0)&(v<0))
    pairs=[]
    for a in np.intersect1d(v[neg],v[pos]):
        pairs.extend(zip(neg[v[neg]==a],pos[v[pos]==a]))
    r=rng(b,20)
    assert len(pairs) and len(neg)>=63
    selected=r.permutation(np.array(pairs))[:24]
    print(b,len(neg),len(pos),len(pairs),len(selected),flush=True)
    layout={k:[] for k in WIDTH}
    for l,h in selected:
        bg=r.choice(neg[neg!=l],62,replace=False)
        for k in WIDTH:
            i=int(r.integers(k))
            a=np.stack([np.insert(bg[:k-1],i,y) for y in (l,h)])
            assert np.array_equal(v[a[0]],v[a[1]]) and (v[a]<0).all()
            assert (j[a[0]]<0).all() and (j[a[1]]>0).sum()==1
            sign=r.permutation(2)
            layout[k].append((a[sign],sign,i))
    return {f'{name}{k}':np.array(val) for k in WIDTH for name,val in zip(('ids','plus','target'),zip(*layout[k]))}
def make(b):
    genes=read(f'genes{b}')['x']
    w,g=compile_all(genes);g=g.reshape(-1,1,2,100)
    ar,a=sample(b,2,10,g)
    assert not ar['bits'][:,:,1].any()
    values=[objective(row) for row in g[:,0]]
    with gzip.open(f'raw/values{b}.json.gz','xt') as f:json.dump([[ratio(v) for v in x] for x in values],f)
    j=np.asarray([int(x[0]>0)-int(x[0]<0) for x in values])
    layouts=grids(b,rawtotal(a)[:,0],j)
    save('bank'+str(b),weights=w.reshape(-1,65),gaps=g,**ar,**layouts)
    f=inputs(a)[:,0]
    p=np.stack([score(read(f'A{s}'),f[:,:33]) for s in SEEDS])
    save("plan"+str(b),f=f,p=p)
if __name__=='__main__':
    seen=previous()
    for b in BLOCK:save(f'genes{b}',x=bank(b,96,seen))
    for b in BLOCK:make(b)
