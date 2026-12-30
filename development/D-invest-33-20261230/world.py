"""Use the same D32 cell and sampling scheme. All actual routes are scored by execution."""
from pathlib import Path
import numpy as np
import csv, hashlib, json
SEEDS=(11,23,37,41,53)
BLOCKS=range(1801,1813)
GROUPS={'Main':(8,12,16),'Long32':(32,),'Long64':(64,)}
FEES=(.1,.4,1.2,.2,.8)
def local(i):
    p=Path('../D-invest-%s-20261230'%i)
    return p if p.exists() else Path('../invest%s'%i)
def check(path='ORIGIN.sha256'):
    for row in Path(path).read_text().splitlines():
        digest,f=row.split('  ')
        for i in [29,32]:f=f.replace('../invest%d/'%i,str(local(i))+'/')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest,f
check()
with np.load(local(29)/'raw/lookup.npz') as z:F=z['values'][:,0]
def rng(i,k):return np.random.default_rng([2026123033,i,k])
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
    alt=src.copy();switch(alt,ix)
    shared.update(src=np.stack([src,alt]),bits=bits,J=b.astype('i1'),K=move.astype('i1'))
    return shared
def execute(u):
    ix=np.arange(len(u['q']))
    f=F[u['s'][:,None],u['h'][:,None],u['ids']]
    hit=((f>0)&(u['src']==u['q'][:,None])).sum(-1)
    addr=u['src'][:,ix,u['J']]
    assert (hit[0]==0).all() and (hit[1]==1).all()
    assert np.array_equal(hit,addr==u['q'])
    bit=u['bits'][ix,(u['q']>0).astype(int)]
    return addr,bit,f
H=12
def params(seed):
    r=rng(seed,2);w=[]
    for i,j in [(4+H,2*H),(4+H,H),(H,2)]:
        a=np.sqrt(6/(i+j));w.extend([r.uniform(-a,a,(i,j)),np.zeros(j)])
    return w
def pack(w):return np.concatenate([a.ravel() for a in w])
def unpack(z):
    shapes=[i.shape for i in params(0)]
    return [v.reshape(i) for v,i in zip(np.split(z,np.cumsum([np.prod(i) for i in shapes])[:-1]),shapes)]
def forward(w,x,cache=False):
    u,b,v,c,p,d=w;hist=[];h=np.zeros((len(x),H))
    for j in range(x.shape[1]):
        t=x[:,j]
        xh=np.concatenate((t,h),1)
        gates=1/(1+np.exp(-(xh@u+b)))
        z,r=gates[:,:H],gates[:,H:]
        xr=np.concatenate((t,h*r),1)
        cand=np.tanh(xr@v+c)
        if cache:hist.append((h,xh,z,r,xr,cand))
        h=h+z*(cand-h)
    return h@p+d,h,hist
def prior(u):
    addr,bit,f=execute(u)
    x=np.empty((*u['src'].shape,4))
    x[...,0]=f/4;x[...,1]=u['src'];x[...,2]=u['q'][:,None];x[...,3]=u['d'][:,None]/16
    out=[]
    for seed in SEEDS:
        with np.load(local(32)/('raw/fit%d.npz'%seed)) as z:w=unpack(z['path'][-1])
        out.append(forward(w,x.reshape(-1,x.shape[-2],4))[0].reshape(2,len(bit),2))
    return np.array(out)
def trainset(stage,L,n=16384):
    r=rng(stage,L)
    u=make(r,n,L,train=True)
    addr,bit,_=execute(u);ix=np.arange(n)
    plan=r.integers(2,size=n,dtype='i1')
    actual=plan^(r.random(n)<.2).astype('i1')
    fee=r.choice(FEES[:3],size=n) if stage==2 else np.zeros(n)
    act=r.integers(1+stage,size=n,dtype='i1')
    c=prior(u)[:,plan,ix,0]
    # The latent arrays below are for reproducibility. Only the selected receipts reach the learner.
    u.update(plan=plan,actual=actual,fee=fee,act=act,c=c)
    return u
