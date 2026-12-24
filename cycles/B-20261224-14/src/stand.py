"""A paired synthetic measuring bench. No gradients through the device."""
from pathlib import Path
import numpy as np
from scipy.special import softmax
import sys,hashlib,io,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261224-07'/'src'))
from mind import Weights,save
B=96
N=256
L=64
F=128
STEPS=1400
EPS=.15
D=6
def seed(i):
    assert i in range(21)
    return 14100000+101*i if i<5 else 14200000+101*(i-5)
def dump(path,meta,data):
    if path.exists():raise FileExistsError(path)
    for k,v in data.items():assert np.isfinite(v).all(),k
    save(path,{**meta,'status':'complete'},data)
def read(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        return {k[:-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False) for k in z.namelist() if k.endswith('.npy')},json.loads(z.read('metadata.json'))
def same(x,y):
    assert x.keys()==y.keys()
    for k,u in x.items():
        v=y[k]
        assert u.dtype==v.dtype and u.shape==v.shape and u.tobytes()==v.tobytes(),k
def digest(d,*values):
    for v in values:d.update(np.ascontiguousarray(v).tobytes())
def instrument(rng,n):
    order=rng.random((n,D)).argsort(1)
    gain=(2*rng.integers(2,size=(n,D))-1).astype('int8')
    return order,gain
def sample(rng,n,length,available):
    # Same nuisance variables per object under all experimental interventions.
    a=rng.standard_normal((D+5+available,n,length),dtype='float32')
    return a
def signals(a,j,b,g,idx):
    # j and b are masks on the 6 physical components, not neural inputs.
    s=a[0];u=a[1:7].transpose(1,0,2)
    x=s+.5*u.sum(1)+.10*a[7]
    zbase=s+np.einsum('ij,ijk->ik',j.astype('float32')-.5,u)
    z=zbase+.10*a[8]
    y=s+.5*np.einsum('ij,ijk->ik',(j&~b).astype('float32'),u)
    t=y+.50*a[9]
    dial=g[:,:,None]*u
    core=dict(x=x,z=z,t=t,y=y,base=zbase,dial=dial,noise=.10*a[10])
    if idx is not None:
        local=dial[np.arange(len(s))[:,None],idx]
        core['trial']=zbase[:,None,:]+local+.10*a[11:].transpose(1,0,2)
    return core
def reading(core,q):
    moved=(q!=0).any(1)
    v=core['base']+np.einsum('ij,ijk->ik',q.astype('float32'),core['dial'])+core['noise']
    return np.where(moved[:,None],v,core['z'])
def moments(x,z,t,trial):
    # All products of the visible readings. No role, normality or target label.
    trio=np.stack((x,z,t),axis=1)
    gram=(trio@trio.transpose(0,2,1))/x.shape[1]
    u,v=np.triu_indices(3)
    basic=gram[:,u,v]
    cross=(trial@trio.transpose(0,2,1))/x.shape[1]
    v2=(trial**2).mean(2,keepdims=True)
    full=np.concatenate((np.broadcast_to(basic[:,None,:],(*trial.shape[:2],6)),cross,v2),axis=2)
    return basic,full
def inputs(obs,length=L,hide=False):
    a=obs['x'][:,:length];z=obs['z'][:,:length]
    t=obs['t'][:,:length] if not hide else np.zeros_like(a)
    return moments(a,z,t,obs['trial'][:,:,:length])
class Block(Weights):
    def __init__(self,rng,k,h,m,dtype='float32'):
        def w(a,b):return rng.normal(0,(2/(a+b))**.5,(a,b))
        self.init(dict(W=w(k,h),b=np.zeros(h),V=w(h,m)*.25,v=np.zeros(m)),dtype)
    def forward(self,x):
        h=np.tanh(x@self.p['W']+self.p['b'])
        logits=h@self.p['V']+self.p['v']
        return logits,h
    def policy(self,x,u):
        y,h=self.forward(x);p=softmax(y,axis=1)
        prob=(1-EPS)*p+EPS/p.shape[1]
        a=(u[:,None]>=np.cumsum(prob,axis=1)[:,:-1]).sum(1)
        return a,(x,h,p,prob)
    def gradient(self,cache,act,reward,n):
        x,h,p,prob=cache
        idx=(np.arange(len(p)),act)
        w=(1-EPS)*p[idx]/prob[idx]*reward/n
        dy=p.copy();dy[idx]-=1
        dy*=w[:,None]
        dh=(dy@self.p['V'].T)*(1-h*h)
        self.g=dict(V=h.T@dy,v=dy.sum(0),W=x.T@dh,b=dh.sum(0))
        return -np.log(prob[idx])@reward/n
def start(g):
    r=np.random.default_rng(g)
    return Block(r,6,16,2),Block(r,10,24,3)
def restore(g,w):
    team=start(g)
    for name,obj in zip(('gate','local'),team):
        obj.p={k:w[f'{name}/{STEPS}/'+k] for k in obj.p}
    return team
def calibrate(g):
    rng=np.random.default_rng(g+7)
    a=sample(rng,1,4096,0)
    zero=np.zeros((1,6),bool)
    v=signals(a,zero,zero,np.ones((1,6),'int8'),None)
    readings=np.column_stack([v[k][0] for k in ('x','z','t')])
    coef=np.linalg.lstsq(readings[:,:2],readings[:,2],rcond=None)[0]
    return readings,coef
def trial_batch(rng):
    order,g=instrument(rng,B)
    idx=order[:,:2]
    count=rng.choice([0,1,2],size=B,p=[.15,.25,.60])
    cases=rng.integers(4,size=B)
    j=order.argsort(1)<count[:,None]
    b=j&np.where(cases[:,None]==0,False,np.where(cases[:,None]==1,True,rng.random((B,D))<.5))
    hist=sample(rng,B,L,2)
    fut=sample(rng,B,16,0)
    coins=rng.random((B,3))
    return order,g,idx,j,b,hist,fut,coins
def train(i,replay=None):
    g=seed(i);rng=np.random.default_rng(g+11)
    team=start(g);gate,local=team
    calibration,coef=calibrate(g)
    out=dict(coef=coef,calibration=calibration)
    for name,obj in zip(('gate','local'),team):obj.snapshot(out,name+'/0')
    record=np.empty((STEPS,B),'uint16')
    gain=np.empty((STEPS,B),'float32')
    costs=np.empty((STEPS,B),'float32')
    strategy=np.empty((STEPS,2))
    snapshots=[]
    dh=hashlib.sha256();ds=hashlib.sha256()
    for step in range(STEPS):
        order,gains,idx,j,b,hist,fut,coins=trial_batch(rng)
        digest(dh,order,gains,j,b,hist,fut,coins)
        h=signals(hist,j,b,gains,idx)
        data,desc=inputs(h)
        run,cache1=gate.policy(data,coins[:,0])
        which,cache2=local.policy(desc.reshape(-1,10),coins[:,1:].ravel())
        selected=(which.reshape(B,2)-1)*run[:,None]
        q=np.zeros((B,D),'int8')
        q[np.arange(B)[:,None],idx]=selected
        # The switch controls access. Unused parallel evaluations are masked and have zero gradient.
        assert (np.count_nonzero(q,axis=1)<=2).all() and not q[run==0].any()
        code=(idx[:,0]+8*idx[:,1]+64*run+128*(1+selected[:,0])+512*(1+selected[:,1])).astype('uint16')
        if replay is not None:assert np.array_equal(replay[step],code)
        record[step]=code
        new=signals(fut,j,b,gains,None)
        prediction=coef[0]*new['x']+coef[1]*reading(new,q)
        previous=coef[0]*new['x']+coef[1]*new['z']
        target=new['t']
        cost=(.005*2*run+.01*np.count_nonzero(q,axis=1)).astype('float32')
        r=((previous-target)**2-(prediction-target)**2).mean(1)-cost
        gain[step]=r;costs[step]=cost
        digest(ds,data,desc*run[:,None,None],prediction,previous,target)
        strategy[step,0]=gate.gradient(cache1,run,r,B)
        strategy[step,1]=local.gradient(cache2,which,np.repeat(r*run,2),B)
        if step in (0,STEPS//2-1,STEPS-1):
            snapshots.append(np.column_stack([cache1[1],cache2[1].reshape(B,-1)*run[:,None]]))
        for name,obj in zip(('gate','local'),team):
            obj.step()
            if step+1 in (STEPS//2,STEPS):obj.snapshot(out,name+'/'+str(step+1))
    out.update(actions=record,gain=gain,cost=costs,objective=strategy,hidden=np.stack(snapshots))
    return out,dh.hexdigest(),ds.hexdigest()
def decode(record):
    a=(record%8).astype(int);b=((record//8)%8).astype(int)
    use=(record//64)%2
    v=((record//128)%4).astype(int)-1;w=((record//512)%4).astype(int)-1
    assert (a!=b).all() and (a<D).all() and (b<D).all()
    q=np.zeros((*record.shape,D),'int8')
    np.put_along_axis(q,a[...,None],v[...,None],axis=-1)
    np.put_along_axis(q,b[...,None],w[...,None],axis=-1)
    assert np.abs(q).max()<=1 and not q[use==0].any()
    return q,use
def decide(team,obs,length=L,hide=False):
    x,desc=inputs(obs,length,hide)
    a,h=team[0].forward(x)
    w,z=team[1].forward(desc.reshape(-1,10))
    run=a.argmax(1).astype('uint8')
    settings=(w.reshape(len(run),-1,3).argmax(2)-1).astype('int8')
    q=settings*run[:,None].astype('int8')
    return dict(gate=a,h_gate=h,h_local=z.reshape(len(run),-1,24)*run[:,None,None],
                local=w.reshape(len(run),-1,3)*run[:,None,None],run=run,q=q,forced=settings)
