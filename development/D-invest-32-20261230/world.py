"""Periodic acquisition task. Private metadata is never part of a policy input."""
from pathlib import Path
import numpy as np
import csv,hashlib
SEEDS=(11,23,37,41,53)
BLOCKS=range(1701,1713)
PANEL={'Main':([8,12,16],128,10),'Long32':([32],256,11),'Long64':([64],256,12),'Ordered':([12],256,13)}
def sibling(i):
    p=Path('../D-invest-%s-20261230'%i)
    return p if p.exists() else Path('../invest%s'%i)
def check(path='ORIGIN.sha256'):
    for row in Path(path).read_text().splitlines():
        digest,f=row.split('  ')
        for i in [29,31]:f=f.replace('../invest%d/'%i,str(sibling(i))+'/')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest,f
check()
with np.load(sibling(29)/'raw/lookup.npz') as z:F=z['values'][:,0]
def rng(i,k):return np.random.default_rng([2026123032,i,k])
def save(name,**d):
    with open(f'raw/{name}.npz','xb') as f:np.savez_compressed(f,**d)
def read(name):
    with np.load(f'raw/{name}.npz') as u:return dict(u)
def write(name,data):
    with open('results/'+name+'.csv','x') as out:
        w=csv.DictWriter(out,fieldnames=data[0]);w.writeheader();w.writerows(data)
def rows(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def signs(r,n):return 2*r.integers(2,size=n,dtype='i1')-1
def make(r,n,L,train=False,ordered=False):
    s=r.integers(1,5,n,dtype='i1') if train else np.zeros(n,'i1')
    h=np.zeros(n,'i2');ix=np.arange(n)
    for k in np.unique(s):
        ok=(F[k,:,:5].max(1)<0)&(F[k,:,5:].max(1)>0)
        if ordered:ok&=(F[k,:,5:].min(1)<0)
        ok[0]=False
        h[s==k]=r.choice(np.flatnonzero(ok),size=sum(s==k))
    v=F[s,h]
    d=r.integers(4,17,n,dtype='i1')
    q=signs(r,n);bits=np.stack([signs(r,n),signs(r,n)],1)
    if ordered:
        ids=np.tile(np.arange(5,17,dtype='i1'),(n,1));m=1
    else:
        m=L//4;plus=r.random((n,L)).argsort(1)<m
        # Sample nonzero values with replacement, separately by sign.
        def sample(mask):
            order=np.argsort(~mask,axis=1)
            return order[ix[:,None],(r.random((n,L))*mask.sum(1)[:,None]).astype(int)]
        ids=np.where(plus,sample(v>0),sample(v<0)).astype('i1')
    f=v[ix[:,None],ids]
    a=np.where(f<0,r.random((n,L)),2.).argsort(1)[:,:m]
    b=np.where(f>0,r.random((n,L)),2.).argmin(1)
    src=np.broadcast_to(-q[:,None],(n,L)).copy()
    src[ix[:,None],a]=q[:,None]
    move=a[ix,r.integers(m,size=n)]
    def switch(src,ix):
        src[ix,move[ix]]*=-1;src[ix,b[ix]]*=-1
    shared=dict(s=s,h=h,d=d,q=q,ids=ids)
    if train:
        switch(src,np.flatnonzero(r.integers(2,size=n)))
        action=r.integers(2,size=n,dtype='i1')
        # Execute only one branch. Do not retain free-channel labels or unused bit outcomes.
        known=((f>0)&(src==q[:,None])).any(1)|(action==1)
        truth=bits[ix,(q==1).astype(int)]
        answer=np.where(known,truth,1)
        pay2=np.where(answer==truth,8,-8)-3*action
        return dict(**shared,src=src,action=action,pay2=pay2.astype('i1'))
    alt=src.copy();switch(alt,ix)
    return dict(**shared,src=np.stack([src,alt]),bits=bits)
def signal(u):return F[u['s'][:,None],u['h'][:,None],u['ids']]
def features(u):
    f=signal(u);src=u['src']
    x=np.empty((*src.shape,4))
    x[...,0]=f/4;x[...,1]=src;x[...,2]=u['q'][:,None];x[...,3]=u['d'][:,None]/16
    return x
if __name__=='__main__':
    for L in (8,12,16):
        data=make(rng(L,1),32768,L,train=True)
        save('train'+str(L),**data)
        print(L,len(data['s']),int(sum(data['action'].astype(int))),data['pay2'].mean()/2)
