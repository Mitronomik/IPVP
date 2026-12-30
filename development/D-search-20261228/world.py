"""Reproducible finite worlds. Y=True represents +1. All probes are disjoint."""
import numpy as np
from itertools import combinations
from pathlib import Path
RAW=Path('raw')
SEEDS=(11,23,37)
KINDS='HNTQ'
D=16
# One 16-bit input = one vertex. For a sign product the parity of masked 1-bits
# gives the negative sign. There are no compiled-in world labels in the learner.
BASE=np.array([1<<j for j in range(16)],dtype='u2')
def masks(k):
    return np.array([sum(1<<j for j in ix) for ix in combinations(range(16),k)],dtype='u2')
PAIR=masks(2)
FOUR=masks(4)
BANK=np.r_[BASE,PAIR]
NEG=(np.bitwise_count(np.arange(65536,dtype='u2'))%2).astype(bool)

def save(key,**values):
    with (RAW/(key+'.npz')).open('xb') as f:np.savez_compressed(f,**values)
def load(key):
    with np.load(RAW/(key+'.npz')) as z:return dict(z)
def chunk(g,n,train):
    # 0:64 fit, 64:128 evaluation, 128:145 R, 145:162 L, 162:179 L-neighbours.
    x=np.empty((n,179),dtype='u2')
    x[:,:162]=g.integers(65536,size=(n,162),dtype='u2')
    delta=g.choice(BASE,(n,17))
    # Reject colliding rows, keeping the randomly assigned flipped coordinates.
    idx=np.arange(n)
    while len(idx):
        x[idx,162:]=x[idx,145:162]^delta[idx]
        order=np.sort(x[idx],axis=1)
        idx=idx[(order[:,1:]==order[:,:-1]).any(1)]
        x[idx,:162]=g.integers(65536,size=(len(idx),162),dtype='u2')
    table=g.integers(2,size=x.shape,dtype='u1').astype(bool)
    fresh=g.integers(2,size=(n,17),dtype='u1').astype(bool)
    sign=g.integers(2,size=n,dtype='u1').astype(bool)
    pair=g.choice(PAIR,n)
    four=g.choice(FOUR,n)
    kind=g.integers(3,size=n,dtype='u1') if train else np.full(n,255,'u1')
    return dict(x=x,table=np.packbits(table,axis=1),fresh=np.packbits(fresh,axis=1),
                pair=pair,four=four,sign=sign,kind=kind)
def outputs(d,key):
    n=len(d['x'])
    k=d['kind'] if key=='train' else np.full(n,KINDS.index(key))
    y=np.unpackbits(d['table'],axis=1,count=179).astype(bool)
    for i,typ in [(0,'pair'),(3,'four')]:
        use=k==i
        y[use]=d['sign'][use,None]^NEG[d['x'][use]&d[typ][use,None]]
    second=np.where((k==1)[:,None],np.unpackbits(d['fresh'],axis=1,count=17),y[:,128:145])
    return y,np.stack([second==y[:,128:145],y[:,145:162]==y[:,162:179]],axis=1)
def predict(x,y,bank,extra):
    # c equals the mean signed correlation. True denotes a positive response.
    idx=np.arange(len(x))
    signs=~NEG[x[:,:64,None]&bank]
    sums=(signs==y[:,:64,None]).sum(1).astype('i2')*2-64
    res={}
    for prefix,m in extra:
        j=np.abs(sums[:,:m]).argmax(1)
        coef=sums[idx,j]/64.
        vote=np.where(NEG[x[:,64:128]&bank[j,None]],-1,1)
        p=.5+.5*coef[:,None]*vote
        res[prefix+'_feature']=bank[j]
        res[prefix+'_sum']=sums[idx,j]
        res[prefix+'_ties']=(np.abs(sums[:,:m])==np.abs(sums[idx,j,None])).sum(1).astype('u2')
        res[prefix]=((p-y[:,64:128])**2).mean(1)
    return res
def measure(d,key):
    y,z=outputs(d,key)
    parts=[]
    for i in range(0,len(y),256):
        sl=slice(i,i+256)
        parts.append(predict(d['x'][sl],y[sl],BANK,[('base',16),('wide',136)]))
    return dict(obs=z,**{k:np.concatenate([p[k] for p in parts]) for k in parts[0]})
def merge(parts):return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
def generate(train):
    g=np.random.default_rng(282801 if train else 282802)
    prefix='train' if train else 'test'
    for i in range(8 if train else 1):
        d=chunk(g,4096,train)
        save(f'{prefix}_world_{i}',**d)
        for key in (['train'] if train else KINDS):
            z=measure(d,key)
            save(f'{key}_outcome_{i}',**z)
def quartic():
    d=load('test_world_0')
    y,_=outputs(d,'Q')
    parts=[predict(d['x'][i:i+32],y[i:i+32],FOUR,[('extra',len(FOUR))]) for i in range(0,len(y),32)]
    save('quartic',**merge(parts))
