"""Sensor prediction and a one-reading bottleneck. All training data are passive."""
from pathlib import Path
import numpy as np
from scipy.special import softmax,expit
import sys,time,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261224-02'/'src'))
from repeat import m,save
N=128
STEPS=1200
ROUNDS=1000
POOL=32768
D=16
class Weights(m.Net):
    def init(self,params,dtype):
        self.p={k:v.astype(dtype) for k,v in params.items()}
        self.dtype=dtype
        self.i=0
        self.m={k:np.zeros_like(v) for k,v in self.p.items()}
        self.s={k:np.zeros_like(v) for k,v in self.p.items()}
    def snapshot(self,data,prefix):
        for k,v in self.p.items():
            assert np.isfinite(v).all()
            data[prefix+'/'+k]=v.copy()

def visible(rec,dt='float32'):
    return (np.eye(4,dtype=dt)[rec%4]*(2*(rec.astype(int)//4)-1)[...,None]).astype(dt)

class Memory(Weights):
    def __init__(self,seed,dtype='float32'):
        self.d=D
        rng=np.random.default_rng(seed)
        def w(a,b):return rng.normal(0,(2/(a+b))**.5,(a,b))
        self.init(dict(W=w(D+4,2*D),b=np.r_[np.ones(D),np.zeros(D)],U=w(D+4,D),
                       u=np.zeros(D),P=w(D,4),p=np.zeros(4)),dtype)
    def predict(self,h):
        return expit(h@self.p['P']+self.p['p'])
    def update(self,h,r):
        return self.gru(visible(r,self.dtype)[None],h)[0]
    def loss(self,rec):
        # rec[t] is the only sensory input. The next reading is used after the prediction.
        p=self.p
        self.zero();G=self.g
        T,n=rec.shape;idx=np.arange(n)
        x=visible(rec[:-1],self.dtype)
        h=None;states=[];cells=[]
        for a in x:
            h,cache=self.gru(a[None],h,True)
            cells.extend(cache);states.append(h)
        H=np.stack(states)
        logits=H@p['P']+p['p']
        q=rec[1:]%4
        y=(rec[1:]//4).astype(self.dtype)
        j=np.arange(T-1)[:,None]
        raw=logits[j,idx,q]
        loss=(np.logaddexp(0,raw)-y*raw).mean()
        dl=np.zeros_like(logits)
        dl[j,idx,q]=(expit(raw)-y)/y.size
        G['P']=H.reshape(-1,D).T@dl.reshape(-1,4)
        G['p']=dl.sum((0,1))
        grad=dl@p['P'].T
        delta=0.
        for (X,Y,z,r,t),g in zip(reversed(cells),reversed(grad)):
            delta=delta+g;old=X[:,4:]
            du=delta*(1-z)*(1-t*t)
            G['U']+=Y.T@du;G['u']+=du.sum(0)
            dy=du@p['U'][4:].T
            dw=np.concatenate((delta*(old-t)*z*(1-z),dy*old*r*(1-r)),1)
            G['W']+=X.T@dw;G['b']+=dw.sum(0)
            delta=delta*z+dy*r+dw@p['W'][4:].T
        return float(loss)

class Attention(Weights):
    def __init__(self,seed,dtype='float32'):
        rng=np.random.default_rng(seed)
        self.init(dict(A=rng.normal(0,.25,(D,32)),a=np.zeros(32),B=rng.normal(0,.14,(32,1)),b=np.zeros(1)),dtype)
    def score(self,h):
        features=np.tanh(h@self.p['A']+self.p['a'])
        return (features@self.p['B']+self.p['b'])[...,0]
    def loss(self,h,before,after):
        # Error on a later frame for every possible one-slot memory write. Last column is wait.
        self.zero()
        n,k,_=h.shape
        z=np.tanh(h@self.p['A']+self.p['a'])
        logit=(z@self.p['B']+self.p['b'])[:,:,0]
        prob=softmax(np.column_stack([logit,np.zeros(n,self.dtype)]),axis=1)
        old=before.mean(1,keepdims=True)
        branches=np.column_stack([old+(after-before)/k,old])
        mean=(prob*branches).sum(1,keepdims=True)
        d=(prob*(branches-mean)/n)[:,:k].reshape(-1,1)
        zz=z.reshape(-1,32)
        self.g['B']=zz.T@d;self.g['b']=d.sum(0)
        back=(d@self.p['B'].T)*(1-zz*zz)
        self.g['A']=h.reshape(-1,D).T@back;self.g['a']=back.sum(0)
        return float(mean.mean())

def passive(rng,n,length,query=False):
    data=rng.integers(2,size=(n,2))
    stochastic=rng.random(n)<1/3
    q=rng.integers(4,size=(length,n))
    # Vary history coverage; at least 40% use unrestricted angles.
    kind=rng.random(n);anchor=rng.integers(4,size=n)
    q=np.where(kind<.30,anchor,np.where(kind<.60,(anchor+q%2)%4,q))
    if query:q[-2:]=rng.integers(4,size=(2,n))
    val=data[np.arange(n),q%2]^(q//2)
    y=np.where(stochastic,rng.integers(2,size=(length,n)),val)
    return (q+4*y).astype('uint8')

def pool(mem,rec,lengths):
    n=len(lengths);ii=np.arange(n)
    h=np.zeros((n,D),mem.dtype)
    for t in range(10):
        sub=lengths>t
        if sub.any():h[sub]=mem.update(h[sub],rec[t,sub])
    new=mem.update(h,rec[10])
    q=rec[11]%4;y=(rec[11]//4).astype(mem.dtype)
    def brier(v):return (mem.predict(v)[ii,q]-y)**2
    return h,brier(h),brier(new)

def encode(x):
    return np.packbits(((x.ravel()[:,None]>>np.arange(3))&1).astype('uint8'))
def unpack(a,shape):
    return (np.unpackbits(a,count=3*int(np.prod(shape))).reshape(-1,3)@np.array([1,2,4],dtype='uint8')).reshape(shape)
def schedules(seed):
    rng=np.random.default_rng(seed+14)
    block=POOL//(N*4)
    for j in range(ROUNDS):
        if j%block==0:order=rng.permutation(POOL).reshape(block,N,4)
        yield order[j%block]

def train(i,dest):
    assert i in range(16)
    seed=7100000+101*i
    path=dest/f'train_{seed}.zip'
    if path.exists():raise FileExistsError(path)
    start=time.monotonic()
    net=Memory(seed);head=Attention(seed+1)
    rng=np.random.default_rng(seed+11)
    records=np.empty((STEPS,13,N),'uint8')
    data={}
    net.snapshot(data,'mem/0');head.snapshot(data,'head/0')
    track=[]
    for j in range(STEPS):
        rec=passive(rng,N,13);records[j]=rec
        track.append(net.loss(rec));net.step()
        if j+1 in (600,1200):net.snapshot(data,'mem/'+str(j+1))
    data['loss_m']=np.array(track)
    data['stream']=encode(records)
    rng=np.random.default_rng(seed+12)
    rec=passive(rng,POOL,12,True)
    lengths=rng.integers(11,size=POOL,dtype='uint8')
    data['candidate']=encode(rec);data['length']=lengths
    h,pre,post=pool(net,rec,lengths)
    track=[];schedule=hashlib.sha256()
    for j,ix in enumerate(schedules(seed),1):
        schedule.update(ix.astype('<u2').tobytes())
        track.append(head.loss(h[ix],pre[ix],post[ix]));head.step()
        if j in (500,1000):head.snapshot(data,'head/'+str(j))
    data['loss_a']=np.array(track)
    assert np.isfinite(data['loss_m']).all() and np.isfinite(data['loss_a']).all()
    save(path,dict(index=i,seed=seed,head=seed+1,record=seed+11,candidates=seed+12,
        ordering=seed+14,order_hash=schedule.hexdigest(),epochs=[STEPS,ROUNDS],batch=N,
        runtime=time.monotonic()-start,external_reward=0,status='complete'),data)
    print(path.name,'complete',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':train(int(sys.argv[1]),Path(sys.argv[2]))
