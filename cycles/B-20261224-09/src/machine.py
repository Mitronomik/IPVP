"""Passive training. Records contain sensor events and the actual output of two new objects."""
import sys,hashlib,time,zipfile,io,json
from pathlib import Path
import numpy as np
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261224-07'/'src'))
from mind import Weights,save
STEPS=2200
N=128
POOL=65536
FIT=2400
D=24
K=15
W=256
COST=.035
DELAYS=[0,8,64,256,1024]

def seed_for(i):
    assert i in range(21)
    return 9100000+101*i if i<5 else 9200000+101*(i-5)

# Sparse inputs. Reports 0:4; readouts 4:36 (4+command+16*y); interruptions 36:38.
def codebook():
    x=np.zeros((38,K),'float32')
    x[:4,:4]=np.eye(4)
    for a in range(16):
        for y in range(2):
            x[4+a+16*y,4+a%8]=2*y-1
            x[4+a+16*y,12]=2*(a//8)-1
    x[36:,13:]=np.eye(2)
    return x
BOOK=codebook()
PART=np.column_stack([np.eye(4)[np.arange(16)%4],2*(np.arange(16)//4%2)-1,
                       2*(np.arange(16)//8)-1]).astype('float32')

def readout(background,law,cmd):
    # Physical simulator only. One command contains channel, toggle and sleeve.
    return ((background>>(cmd%4))&1)^((cmd//4%2)&law)

def passive(rng,n,delay):
    s=rng.integers(2,size=n)
    grade=rng.integers(2,size=n)
    reports=(rng.random((4,n))<np.where(grade,.18,.42))^s
    b=rng.integers(16,size=n)
    u=rng.integers(16,size=n)
    k=np.where(rng.random(n)<.5,u%4,rng.integers(4,size=n))
    v=k+4*rng.integers(2,size=n)+8*(u//8)
    ab=np.stack([u,v])
    observed=4+ab+16*readout(b,s,ab)
    other=36+rng.integers(2,size=(delay,n))
    # Training labels are visible emissions on objects with inputs 0 and 1.
    return np.vstack([2*grade+reports,observed,other,s,1-s]).astype('uint8')

class Brain(Weights):
    def __init__(self,seed,dtype='float32'):
        self.d=D
        rng=np.random.default_rng(seed)
        def w(a,b):return rng.normal(0,(2/(a+b))**.5,(a,b))
        self.init(dict(W=w(D+K,2*D),b=np.r_[np.ones(D),np.zeros(D)],U=w(D+K,D),
                       u=np.zeros(D),P=w(D,3),p=np.zeros(3)),dtype)
    def predict(self,h):
        return expit(h@self.p['P']+self.p['p'])
    def walk(self,events,h=None):
        return self.gru(BOOK[events].astype(self.dtype,copy=False),h)[0]
    def loss(self,rec):
        self.zero();G=self.g;p=self.p
        x=BOOK[rec[:-2]].astype(self.dtype,copy=False)
        h=None;states=[];cells=[]
        for a in x:
            h,cache=self.gru(a[None],h,True)
            cells.extend(cache);states.append(h)
        H=np.stack(states)
        logits=H@p['P']+p['p']
        target=np.zeros_like(logits)
        target[:,:,:2]=rec[-2:].T
        target[6:,:,2]=rec[6:-2]-36
        weight=np.zeros((len(H),1,3),self.dtype)
        weight[3,:,:2]=.25
        weight[5,:,:2]=.35
        weight[6:,:,:2]=.40/(len(H)-6)
        weight[6:,:,2]=.30/(len(H)-6)
        weight/=x.shape[1]
        loss=((np.logaddexp(0,logits)-target*logits)*weight).sum()
        dl=(expit(logits)-target)*weight
        G['P']=H.reshape(-1,D).T@dl.reshape(-1,3)
        G['p']=dl.sum((0,1))
        grad=dl@p['P'].T
        delta=0.
        for (X,Y,z,r,t),g in zip(reversed(cells),reversed(grad)):
            delta=delta+g;old=X[:,K:]
            du=delta*(1-z)*(1-t*t)
            G['U']+=Y.T@du;G['u']+=du.sum(0)
            dy=du@p['U'][K:].T
            dw=np.concatenate((delta*(old-t)*z*(1-z),dy*old*r*(1-r)),1)
            G['W']+=X.T@dw;G['b']+=dw.sum(0)
            delta=delta*z+dy*r+dw@p['W'][K:].T
        return float(loss)

def features(prob,first,second):
    # Does not receive grades, background, output bits, equality flag or correctness.
    return np.concatenate([2*prob-1,PART[first],PART[second]],axis=-1)

class Planner(Weights):
    def __init__(self,seed,dtype='float32'):
        rng=np.random.default_rng(seed)
        def w(a,b):return rng.normal(0,(2/(a+b))**.5,(a,b))
        self.init(dict(A=w(14,64),a=np.zeros(64),B=w(64,32),b=np.zeros(32),
                       C=w(32,1)*.15,c=np.zeros(1)),dtype)
    def forward(self,x):
        p=self.p
        u=np.tanh(x@p['A']+p['a'])
        v=np.tanh(u@p['B']+p['b'])
        return u,v,(v@p['C']+p['c'])[...,0]
    def loss(self,x,y):
        self.zero();p=self.p;G=self.g
        u,v,s=self.forward(x);err=s-y
        g=err[:,None]/len(x)
        G['C']=v.T@g;G['c']=g.sum(0)
        g=(g@p['C'].T)*(1-v*v)
        G['B']=u.T@g;G['b']=g.sum(0)
        g=(g@p['B'].T)*(1-u*u)
        G['A']=x.T@g;G['a']=g.sum(0)
        return float(.5*(err**2).mean())

def examples(brain,rec):
    h=brain.walk(rec[:4]);prior=brain.predict(h)[:,:2]
    posterior=brain.predict(brain.walk(rec[4:6],h))[:,:2]
    u,v=(rec[4:6]-4)%16
    x=features(prior,u,v)
    actual=rec[-2:].T
    return x,(((actual-prior)**2-(actual-posterior)**2).mean(1))

def batches(seed):
    rng=np.random.default_rng(seed+13)
    for j in range(FIT):
        if j%256==0:order=rng.permutation(POOL).reshape(256,256)
        yield order[j%256]

def train(i,records=None):
    seed=seed_for(i)
    net=Brain(seed);plan=Planner(seed+1)
    data={};net.snapshot(data,'brain/0');plan.snapshot(data,'plan/0')
    rng=np.random.default_rng(seed+11)
    stream=np.empty((STEPS,16,N),'uint8')
    losses=[]
    for j in range(STEPS):
        rec=passive(rng,N,8)
        if records is not None:
            assert np.array_equal(rec,records['stream'][j])
            rec=records['stream'][j]
        stream[j]=rec
        losses.append(net.loss(rec));net.step()
        if j+1 in (STEPS//2,STEPS):net.snapshot(data,'brain/'+str(j+1))
    other=passive(np.random.default_rng(seed+12),POOL,0)
    if records is not None:
        assert np.array_equal(other,records['passive'])
        other=records['passive']
    data.update(stream=stream,passive=other,brain_loss=np.array(losses))
    x,y=examples(net,other)
    losses=[];digest=hashlib.sha256()
    for j,index in enumerate(batches(seed),1):
        digest.update(index.astype('<u4').tobytes())
        losses.append(plan.loss(x[index],y[index]));plan.step()
        if j in (FIT//2,FIT):plan.snapshot(data,'plan/'+str(j))
    data['plan_loss']=np.array(losses)
    return data,digest.hexdigest()

def get(z,key):return np.load(io.BytesIO(z.read(key+'.npy')),allow_pickle=False)
def restore(path,i):
    g=seed_for(i)
    net=Brain(g);plan=Planner(g+1)
    with zipfile.ZipFile(path) as z:
        for obj,prefix in [(net,'brain/'+str(STEPS)),(plan,'plan/'+str(FIT))]:
            obj.p={k:get(z,prefix+'/'+k) for k in obj.p}
    return net,plan

def write(path,meta,data):
    if path.exists():raise FileExistsError(path)
    for k,a in data.items():assert np.isfinite(a).all(),k
    save(path,{**meta,'external_reward':0,'status':'complete'},data)
if __name__=='__main__':
    i=int(sys.argv[1]);g=seed_for(i)
    dest=Path(sys.argv[2])/f'learn_{g}.zip'
    assert not dest.exists()
    start=time.monotonic()
    data,digest=train(i)
    write(dest,dict(index=i,seed=g,plan=g+1,history=g+11,passive=g+12,order=g+13,
        order_sha256=digest,steps=[STEPS,FIT],batch=[N,256],width=D,seconds=time.monotonic()-start),data)
    print(g,'trained',round(time.monotonic()-start,2),flush=True)
