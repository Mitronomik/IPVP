"""One global recurrent state. Only passive sensory frames train its forecasts and probe scores."""
from pathlib import Path
import numpy as np
from scipy.special import expit
import sys,time,hashlib,io,zipfile,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261224-07'/'src'))
from mind import Weights,save
N=128
STEPS=1600
ROUNDS=1000
POOL=32768
D=24
UNSEEN=np.array([0,7,11,12])
TRAIN=np.setdiff1d(np.arange(16),UNSEEN)

def response(law,slot):
    return (slot%2)^((law>>(slot//2))&1)

def observe(z,dt):
    # A visible record encodes only the address (type and feature) and the received sign.
    return (np.eye(8,dtype=dt)[z%8]*np.where(z>=8,1,-1)[...,None]).astype(dt)

class State(Weights):
    def __init__(self,seed,dtype='float32'):
        self.d=D
        rng=np.random.default_rng(seed)
        def w(a,b):return rng.normal(0,(2/(a+b))**.5,(a,b))
        self.init(dict(W=w(D+8,2*D),b=np.r_[np.ones(D),np.zeros(D)],U=w(D+8,D),
                       u=np.zeros(D),P=w(D,8),p=np.zeros(8)),dtype)
    def predict(self,h):
        return expit(h@self.p['P']+self.p['p'])
    def update(self,h,r):
        return self.gru(observe(r,self.dtype)[None],h)[0]
    def loss(self,rec):
        p=self.p
        self.zero();G=self.g
        T,n=rec.shape;idx=np.arange(n)
        x=observe(rec[:-1],self.dtype)
        h=None;states=[];cells=[]
        for a in x:
            h,cache=self.gru(a[None],h,True)
            cells.extend(cache);states.append(h)
        H=np.stack(states)
        logits=H@p['P']+p['p']
        q=rec[1:]%8
        y=(rec[1:]//8).astype(self.dtype)
        j=np.arange(T-1)[:,None]
        raw=logits[j,idx,q]
        loss=(np.logaddexp(0,raw)-y*raw).mean()
        dl=np.zeros_like(logits)
        dl[j,idx,q]=(expit(raw)-y)/y.size
        G['P']=H.reshape(-1,D).T@dl.reshape(-1,8)
        G['p']=dl.sum((0,1))
        grad=dl@p['P'].T
        delta=0.
        for (X,Y,z,r,t),g in zip(reversed(cells),reversed(grad)):
            delta=delta+g;old=X[:,8:]
            du=delta*(1-z)*(1-t*t)
            G['U']+=Y.T@du;G['u']+=du.sum(0)
            dy=du@p['U'][8:].T
            dw=np.concatenate((delta*(old-t)*z*(1-z),dy*old*r*(1-r)),1)
            G['W']+=X.T@dw;G['b']+=dw.sum(0)
            delta=delta*z+dy*r+dw@p['W'][8:].T
        return float(loss)

class Router(Weights):
    def __init__(self,seed,dtype='float32'):
        rng=np.random.default_rng(seed)
        self.init(dict(A=rng.normal(0,.8,(2,32)),a=rng.normal(0,.4,32),B=rng.normal(0,.12,(32,1)),b=np.zeros(1)),dtype)
    def score(self,x):
        return (np.tanh((2*x-1)@self.p['A']+self.p['a'])@self.p['B']+self.p['b'])[...,0]
    def loss(self,x,y):
        self.zero()
        f=2*x-1
        z=np.tanh(f@self.p['A']+self.p['a'])
        diff=z@self.p['B']+self.p['b']-y[:,None]
        v=diff/len(y)
        self.g['B']=z.T@v;self.g['b']=v.sum(0)
        back=(v@self.p['B'].T)*(1-z*z)
        self.g['A']=f.T@back;self.g['a']=back.sum(0)
        return float(.5*(diff**2).mean())

def history(rng,n,length=25):
    laws=rng.choice(TRAIN,(length,n))
    redraw=rng.random((length,n))<.06
    for j in range(1,length):laws[j]=np.where(redraw[j],laws[j],laws[j-1])
    q=rng.integers(8,size=(length,n))
    measured=response(laws,q)^(rng.random((length,n))<.04)
    return (q+8*measured).astype('uint8'),laws

def separate(rng):
    # One passive pair per type under a fixed rule during this pair; different physical instances.
    seq,laws=history(rng,POOL,24)
    length=rng.integers(1,25,size=POOL)
    last=laws[length-1,np.arange(POOL)]
    q=2*np.arange(4)+rng.integers(2,size=(POOL,4))
    both=np.stack([q,q^1])
    outcomes=response(last[:,None],both)^(rng.random(both.shape)<.04)
    return seq,length.astype('uint8'),(both+8*outcomes).astype('uint8')

def pairs(mem,seq,length,views):
    # No law, correctness bit, fault flag or reset marker enters this computation.
    n=len(length);h=np.zeros((n,D),mem.dtype)
    for j,r in enumerate(seq):
        sub=length>j
        if sub.any():h[sub]=mem.update(h[sub],r[sub])
    pred=mem.predict(h)
    u=views[0]%8;target=views[1]%8
    assert np.array_equal(u^1,target)
    before=np.take_along_axis(pred,target,1)
    inp=np.stack([np.take_along_axis(pred,u,1),before],axis=-1).reshape(-1,2)
    truth=(views[1]//8).astype(mem.dtype)
    after=np.zeros_like(before)
    for k in range(4):
        z=mem.update(h,views[0,:,k])
        after[:,k]=mem.predict(z)[np.arange(n),target[:,k]]
    return inp,((before-truth)**2-(after-truth)**2).ravel()

def schedule(seed):
    rng=np.random.default_rng(seed+15)
    for j in range(ROUNDS):
        if j%512==0:order=rng.permutation(POOL*4).reshape(512,256)
        yield order[j%512]

def pack(v):
    assert v.max()<=15 and v.min()>=0 and v.size%2==0
    return (v.ravel()[::2]+16*v.ravel()[1::2]).astype('uint8')
def unpack(z,shape):
    return np.stack((z%16,z//16),axis=1).reshape(shape)
def get(z,k):
    return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def restore(path,seed):
    mem=State(seed);router=Router(seed+1)
    with zipfile.ZipFile(path) as z:
        for obj,prefix in [(mem,'memory/1600'),(router,'router/1000')]:
            obj.p={k:get(z,prefix+'/'+k) for k in obj.p}
    return mem,router

def run(i,dest):
    assert 0<=i<16
    seed=8100000+i*101
    path=dest/f'train_{seed}.zip'
    if path.exists():raise FileExistsError(path)
    start=time.monotonic()
    net=State(seed);choice=Router(seed+1)
    rng=np.random.default_rng(seed+11)
    records=np.empty((STEPS,25,N),'uint8')
    data={}
    net.snapshot(data,'memory/0');choice.snapshot(data,'router/0')
    track=[]
    for j in range(STEPS):
        rec,_=history(rng,N);records[j]=rec
        track.append(net.loss(rec));net.step()
        if j+1 in (800,1600):net.snapshot(data,'memory/'+str(j+1))
    data['loss_m']=np.array(track)
    data['stream']=pack(records)
    seq,ll,views=separate(np.random.default_rng(seed+12))
    data.update(prefix=pack(seq),length=ll,views=pack(views))
    features,target=pairs(net,seq,ll,views)
    track=[];digest=hashlib.sha256()
    for j,ix in enumerate(schedule(seed),1):
        digest.update(ix.astype('<u4').tobytes())
        track.append(choice.loss(features[ix],target[ix]));choice.step()
        if j in (500,1000):choice.snapshot(data,'router/'+str(j))
    data['loss_q']=np.array(track)
    assert np.isfinite(data['loss_m']).all() and np.isfinite(data['loss_q']).all()
    save(path,dict(index=i,seed=seed,router=seed+1,history=seed+11,candidates=seed+12,
        ordering=seed+15,order_hash=digest.hexdigest(),epochs=[STEPS,ROUNDS],batches=[N,256],
        train=TRAIN.tolist(),test=UNSEEN.tolist(),runtime=time.monotonic()-start,external_reward=0,status='complete'),data)
    print(path.name,'complete',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
