"""Fresh coupled worlds and standardized causal probes. No teacher signals in native trials."""
from link34 import *
import exam as prev
PANELS=['Main','Echo','Twice','Noise']
MODES=['D35','D34','masked','reset']
N=32
def tape(b):
    r=rand(2,b);d=(64,N)
    return dict(p=r.integers(2,size=d,dtype='i1'),bit=base.signs(r,d),
                row=r.choice(old('test_pool')['eligible'],size=d).astype('i2'),
                z=r.random(d)<.35,fake=r.random((*d,3))<.35,noise=r.random(d)<.1,
                tau=r.integers(16,33,N,dtype='i1'),early=r.integers(12,17,N,dtype='i1'),
                late=r.integers(32,37,N,dtype='i1'))
def schedule(t,name):
    twice=name=='Twice'
    tau=t['late' if twice else 'tau']
    old_id=1 if twice else 0
    dest=np.array([1,0,2] if twice else [0,1,2],dtype='i1')
    now=np.arange(T)[:,None,None]
    live=np.where(now>=tau,dest[None,:,None],(now>=t['early'])*old_id)
    return tau,old_id,dest,live
def environment(t,name):
    tau,old_id,dest,live=schedule(t,name)
    p=t['p'];a=p^t['z'];direct=a^t['noise'] if name=='Noise' else a
    msg=np.where(live[...,None]==np.arange(3),direct[:,None,:,None],
                 p[:,None,:,None]^t['fake'][:,None,:,:])
    if name=='Echo':msg[...,0]=np.where(live!=0,p[:,None,:],msg[...,0])
    shape=(T,6,3,N)
    m=np.empty((*shape,4),dtype='i1')
    for j,map_ in enumerate(PERM):
        m[:,j,:,:,:3]=msg[...,np.argsort(map_)]
    m[...,3]=p[:,None,None,:]
    phys=PERM[np.arange(6)[None,:,None,None],live[:,None,:,:]]
    gross=np.where(m==0,25,np.where(a[:,None,None,:,None],40,40*t['bit'][:,None,None,:,None]))
    pay=(gross-np.array([1,1,1,0])).astype('i1')
    return (m[...,3],m,pay,np.broadcast_to(a[:,None,None,:],shape),phys)
def netset():
    return [[base.restore(fn('fit%d'%s)['path'][-1]) for s in SEEDS] for fn in (read,old)]
def trial(t,name,nets):
    w=environment(t,name)
    flat=tuple(z.reshape(T,-1,4) if z.ndim==5 else z.reshape(T,-1) for z in w)
    out=np.array([[prev.play(flat,model,method) for model in nets[cohort]]
           for cohort,method in [(0,'native'),(1,'native'),(0,'masked'),(0,'reset')]])
    out=out.reshape(4,5,T,6,3,N)
    cycle=prev.cycle(flat).reshape(T,6,3,N)
    for k,j in enumerate(schedule(t,name)[0]):
        at=out[:,:,:j,:,:,k];assert np.all(at==at[...,0:1])
        a=out[:,:,j,:,:,k]%4;assert np.all(a==a[...,0:1])
    return out,cycle
def probes(t,nets):
    # Axes: current instrument, preceding role (none, +1 mod3, +2 mod3),
    # sign of next forecast, loss (0 means win), base, action.
    p=t['p'];a=p^t['z'];one=np.ones(N,dtype='i1')
    def vignette(port,other):
        pp=p[:8];mm=a[:8];ac=one[None,:]*port+np.zeros_like(pp)
        if other:
            pp=np.vstack((p[8:16],one,pp))
            mm=np.vstack((a[8:16],one,mm))
            ac=np.vstack((np.full((9,N),(port+other)%3),ac))
        h=len(pp)
        x=np.zeros((h+2,N,8))
        x[:h, :,0]=2*pp-1;x[h,:,0]=1
        for k in range(h):
            y=(np.where(mm[k],39,24) if not (other and k==8) else -41*one)
            base.feedback(x,k,np.arange(N),ac[k],mm[k],y)
            x[k+1,:,5]=x[k,:,0]
        base.feedback(x,h,np.arange(N),port*one,one,39*one);x[h+1,:,5]=1
        return x
    def evaluate(x,w):
        h=np.zeros((N,12))
        for xx in x[:-1]:h=base.step(w,xx,h)[0]
        y=np.broadcast_to(x[-1],(2,2,N,8)).copy()
        y[0,:,:,0]=-1;y[1,:,:,0]=1;y[:,1,:,7]=-41/40
        _,o,_=base.step(w,y.reshape(-1,8),np.tile(h,(4,1)))
        return base.probs(o).reshape(2,2,N,4)
    examples=[[vignette(port,other) for other in range(3)] for port in range(3)]
    result=np.array([[[[evaluate(x,w) for x in group] for group in examples] for w in net] for net in nets])
    assert np.isfinite(result).all() and np.allclose(result.sum(-1),1)
    return result
def run():
    check('LOCK.sha256');nets=netset()
    for b in BLOCKS:
        t=tape(b);save('tape%d'%b,**t)
        for name in PANELS:
            out,cycle=trial(t,name,nets)
            save('%s%d'%(name,b),selected=out,cycle=cycle)
        save('probe%d'%b,prob=probes(t,nets))
        print(b,'OK',flush=True)
if __name__=='__main__':run()
