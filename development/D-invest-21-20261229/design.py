"""Generate challenge pairs. No labels or gene IDs are inputs to the selector."""
from learn import *
from values17 import objective,ratio
import gzip,json
from fractions import Fraction as Q
BLOCK=range(601,613)
SIZES=(1,5,63)
NOBS=(10,80)
def seen_before():
    ss=excluded()
    for b in (1,2):
        for j in range(16):
            with np.load(PRE/f'raw/train{b}_{j:02}.npz') as u:
                ss.update(sig(x) for x in u['genes'].reshape(-1,7))
    for b in TEST:
        ss.update(sig(x) for x in prior(f'screen{b}')['genes'].reshape(-1,7))
    return ss

def data(b,stream,m,gaps):
    ar,x=sample(b,stream,m,gaps)
    assert not ar['bits'][:,:,1].any()
    # Keep packed purchases and all potential K, 4 bits per outcome.
    k=ar['k']
    code=(k[:,:,::2].astype('u1')<<4)|k[:,:,1::2].astype('u1')
    tag=f'world{b}_{stream}'
    for j in range(0,len(k),384):
        sl=slice(j,j+384)
        save(tag+'_'+str(j//384),tau=ar['tau'][sl],code=code[sl],buy=ar['bits'][sl,0,0])
    return x[:,0]

def layouts(b,n,observed,J):
    # Each y has a disjoint matching pair. Distractors may recur across distinct panels.
    v=rawtotal(observed[:,None])[:,0]
    bad=np.flatnonzero((J<0)&(v<0));good=np.flatnonzero((J>0)&(v<0))
    pairs=[]
    for a in np.intersect1d(v[bad],v[good]):
        pairs.extend(zip(bad[v[bad]==a],good[v[good]==a]))
    r=rng(b,10+n)
    assert len(pairs) and len(bad)>=63,(b,n,len(bad),len(pairs))
    selected=r.permutation(np.array(pairs))[:32]
    print('block',b,'n',n,'neg, positive losers, possible, selected',len(bad),len(good),len(pairs),len(selected),flush=True)
    layout={}
    for i,(l,h) in enumerate(selected):
        bg=r.choice(bad[bad!=l],62,replace=False)
        for k in SIZES:
            p=int(r.integers(k))
            a=np.stack([np.insert(bg[:k-1],p,y) for y in (l,h)])
            assert np.array_equal(v[a[0]],v[a[1]]) and (v[a]<0).all()
            assert (J[a[0]]<0).all() and (J[a[1]]>0).sum()==1
            sign=r.permutation(2)
            layout.setdefault(k,[]).append((a[sign],sign,p+1))
    out={}
    for k in SIZES:
        for name,val in zip(('ids','plus','target'),zip(*layout[k])):
            out[f'{name}{n}_{k}']=np.array(val)
    return out
def panel(x,ids):
    a=x[ids.reshape(-1,ids.shape[-1])]
    return np.concatenate([np.zeros_like(a[:,:1]),a],1)
def model(s,old=False):
    f=prior if old else read
    return f('A'+str(s)),f('G'+str(s))
def plans(a):
    assert (rawtotal(a)[:,1:]<0).all() and (rawtotal(a)[:,0]==0).all()
    z=dict(nearest=1+rawtotal(a)[:,1:].argmax(1))
    for old in [False,True]:
        for s in SEEDS:
            label=('old' if old else 'new')+str(s)+'_'
            p=offer(a,*model(s,old))
            assert not p['lead'].any() and p['strict'][:,1:].all()
            z.update({label+k:v for k,v in p.items() if k not in ['strict','lead']})
    return z
def values(b):
    with gzip.open(f'raw/truth{b}.json.gz','rt') as f:
        return [[Q(*map(int,y)) for y in x] for x in json.load(f)]
def block(b,genes):
    w,gap=compile_all(genes);w=w.reshape(-1,65);gap=gap.reshape(-1,1,2,100)
    obs=np.concatenate([data(b,2,10,gap),data(b,3,70,gap)],2)
    truth=[objective(g) for g in gap[:,0]]
    with gzip.open(f'raw/truth{b}.json.gz','xt') as f:json.dump([[ratio(v) for v in x] for x in truth],f)
    J=np.asarray([int(x[0]>0)-int(x[0]<0) for x in truth])
    out={};choice={}
    for n in NOBS:
        a=obs[:,:,:n]
        layout=layouts(b,n,a,J)
        out.update(layout)
        for k in SIZES:
            inputs=panel(a,layout[f'ids{n}_{k}'])
            z=plans(inputs)
            choice.update({f'b{n}_{k}_'+key:v for key,v in z.items()})
    save('bank'+str(b),weights=w,gaps=gap,genes=genes.reshape(-1,7),obs=obs,**out)
    save('plan'+str(b),**choice)
def main():
    from multiprocessing import Pool
    seen=seen_before()
    tasks=[(b,bank(b,192,seen)) for b in BLOCK]
    with Pool(3) as pool:pool.starmap(block,tasks)
if __name__=='__main__':main()
