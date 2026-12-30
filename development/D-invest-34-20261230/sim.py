"""Use the same D32 cell and sampling scheme. All actual routes are scored by execution."""
from pathlib import Path
import numpy as np
import csv, hashlib, json
SEEDS=(11,23,37,41,53)
BLOCKS=range(1901,1913)
def local(i):
    p=Path('../D-invest-%s-20261230'%i)
    return p if p.exists() else Path('../invest%s'%i)
def check(path='ORIGIN.sha256'):
    for row in Path(path).read_text().splitlines():
        digest,f=row.split('  ')
        for i in [29,32,33]:f=f.replace('../invest%d/'%i,str(local(i))+'/')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest,f
check()
with np.load(local(29)/'raw/lookup.npz') as z:F=z['values'][:,0]
def rng(i,k):return np.random.default_rng([2026123034,i,k])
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
T=64
PANELS=['Main','Echo','Noise','NoExit']
def pool(test):
    n=4096
    u=make(rng(1,int(test)),n,12,train=not test)
    old=prior(u)
    addr,_,_=execute(u)
    decisions=[]
    for i,seed in enumerate(SEEDS):
        with np.load(local(33)/('raw/fit1_%d.npz'%seed)) as z:w=z['path'][-1]
        a,b,d,e,f,g=np.split(w,[48,64,320,336,368])
        x=np.stack(np.broadcast_arrays(old[i,:,:,0][:,None],u['q'],addr),-1)
        h=np.tanh(x@a.reshape(3,16)+b)
        h=np.tanh(h@d.reshape(16,16)+e)
        decisions.append(h@f.reshape(16,2)+g)
    head=np.stack(decisions)
    mask=((old.argmax(-1)==np.array([1,0])[:,None]).all((0,1))
          &(head.argmax(-1)==np.array([1,0])[:,None]).all((0,1,2)))
    assert mask.any()
    print('test' if test else 'train',mask.sum(),'/',n,'retained',flush=True)
    save('test_pool' if test else 'train_pool',**u,old=old,head=head,eligible=np.where(mask)[0])
def tape(num,eligible,test=False):
    r=rng(5 if test else 4,num)
    n=64 if test else 128
    dims=(T,n);shape=(T,n,3)
    p=r.integers(2,size=dims,dtype='i1')
    data=dict(row=r.choice(eligible,size=dims).astype('i2'),p=p,bit=signs(r,dims),
            z=r.random(dims)<.35,fake=r.random(shape)<.35,noise=r.random(dims)<.10,
            tau=r.integers(16 if test else 12,33,size=n,dtype='i1'))
    if not test:
        data.update(dest=r.integers(3,size=n,dtype='i1'),echo=r.integers(2,size=n,dtype='i1'))
    return data
def env(t,panel=None):
    n=len(t['tau'])
    if panel is None:
        dest=t['dest'];echo=t['echo']
    else:
        dest=np.repeat(np.arange(3,dtype='i1'),n)
        echo=np.full(3*n,panel=='Echo')
    def axis(k):
        a=t[k]
        return a if panel is None else np.concatenate([a]*3,axis=1)
    p=axis('p');bit=axis('bit');a=p^axis('z')
    active=(np.arange(T)[:,None]>=axis_tau(t,panel))&(dest!=0)
    good=np.where(active,3 if panel=='NoExit' else dest,0)
    m=np.empty((*p.shape,4),'i1')
    m[...,3]=p
    m[...,:3]=p[:,:,None]^axis('fake')
    m[...,0]=np.where(active&(echo==1),p,m[...,0])
    direct=a^axis('noise') if panel=='Noise' else a
    m[...,:3]=np.where(good[...,None]==np.arange(3),direct[...,None],m[...,:3])
    # Eligible frozen D32 recommendations are P. D33 waits iff the returned address matches Q.
    gross=np.where(m==0,25,np.where(a[:,:,None]==1,40,40*bit[:,:,None]))
    pay=(gross-np.array([1,1,1,0])).astype('i1')
    return p,m,pay,a,good
def axis_tau(t,panel):
    return t['tau'] if panel is None else np.tile(t['tau'],3)
def token(action,m,pay):
    return (action+4*m+8*(pay<0)).astype('u1')
if __name__=='__main__':pool(False)
