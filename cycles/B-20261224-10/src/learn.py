"""Frozen first guesses and a recurrent prediction model. No error tags or trust labels."""
from pathlib import Path
import numpy as np
import sys,hashlib,time,json,io,zipfile
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'B-20261224-09'
sys.path.insert(0,str(OLD/'src'))
from machine import Weights,seed_for,restore,get,write
D=24
H=48
B=128
T=25
STEPS=2000
IMAGE_STEPS=480
N=256
def seed(i):
    assert i in range(21)
    return 10100000+101*i if i<5 else 10200000+101*(i-5)
def source(i):return OLD/'artifacts'/f'learn_{seed_for(i)}.zip'
def prior(i):
    net,_=restore(source(i),i)
    # Index = sign + 2 * source category; no label enters.
    h=net.walk(np.tile(np.arange(4,dtype='uint8'),(4,1)))
    return h,net.predict(h)[:,:2]
def panel():
    # 2 lengths, 4 locations, 2 orientations; targets are hidden originals.
    images=np.zeros((2,4,2,4,4),'float32')
    for v in range(2):
        for j in range(4):
            images[v,j,0,j,1-v:3+v]=1
            images[v,j,1,1-v:3+v,j]=1
    # In 100 training examples per pattern the visible orientation is right 80 or 98 times.
    correct=np.repeat([80,98],8)
    count=np.where(np.arange(16)%2,correct,100-correct)
    return images.reshape(16,16),count.astype('uint8')
class Optics(Weights):
    def __init__(self,g,dtype='float32'):
        rng=np.random.default_rng(g)
        self.init(dict(A=rng.normal(0,.25,(16,32)),a=np.zeros(32),
                       V=rng.normal(0,.22,(32,1)),v=np.zeros(1)),dtype)
    def forward(self,x):
        p=self.p
        h=np.tanh(x@p['A']+p['a'])
        return h,(h@p['V']+p['v'])[:,0]
    def loss(self,x,freq):
        self.zero();p=self.p
        h,u=self.forward(x);y=freq.astype(self.dtype)/100
        grad=(expit(u)-y)[:,None]/len(x)
        delta=(grad@p['V'].T)*(1-h*h)
        self.g=dict(V=h.T@grad,v=grad.sum(0),A=x.T@delta,a=delta.sum(0))
        return float((np.logaddexp(0,u)-u*y).mean())

def encode(p):
    # Continuous inputs. Confidence is a rescaling of distance from 1/2.
    z=2*p-1
    return np.stack([z,4*(abs(z)-.8)],axis=-1)
def observation(p,y):
    return np.concatenate([encode(p),(2*y.astype(p.dtype)-1)[...,None]],axis=-1)

class Adaptive(Weights):
    def __init__(self,g,dtype='float32'):
        self.d=D
        rng=np.random.default_rng(g)
        def w(a,b):return rng.normal(0,(2/(a+b))**.5,(a,b))
        self.init(dict(W=w(D+3,2*D),b=np.r_[np.ones(D),np.zeros(D)],
                 U=w(D+3,D),u=np.zeros(D),A=w(D+3,H),a=np.zeros(H),
                 V=w(H,1),v=np.zeros(1)),dtype)
    def forward(self,h,guess,aux):
        p=self.p
        x=np.concatenate([h,encode(guess),aux[...,None]],axis=-1)
        z=np.tanh(x@p['A']+p['a'])
        return x,z,(z@p['V']+p['v'])[...,0]
    def loss(self,rec,table):
        # The prediction at t reads h[t], never the outcome at t.
        self.zero();G=self.g;p=self.p
        raw=table[rec%4].astype(self.dtype)
        y=((rec>>2)%2).astype(self.dtype)
        aux=(rec>>3).astype(self.dtype)-1
        obs=observation(raw[:-1],y[:-1])
        h=np.zeros((rec.shape[1],D),self.dtype)
        states=[h];cache=[]
        for a in obs:
            h,one=self.gru(a[None],h,True)
            cache.extend(one);states.append(h)
        x,z,u=self.forward(np.stack(states),raw,aux)
        du=(expit(u)-y).reshape(-1,1)/y.size
        G['V']=z.reshape(-1,H).T@du;G['v']=du.sum(0)
        da=(du@p['V'].T)*(1-z.reshape(-1,H)**2)
        G['A']=x.reshape(-1,D+3).T@da;G['a']=da.sum(0)
        dx=(da@p['A'][:D].T).reshape(len(rec),-1,D)
        delta=0.
        for (X,Y,gate,r,cand),g in zip(reversed(cache),reversed(dx[1:])):
            delta=g+delta;old=X[:,3:]
            dy=delta*(1-gate)*(1-cand*cand)
            G['U']+=Y.T@dy;G['u']+=dy.sum(0)
            dh=dy@p['U'][3:].T
            dw=np.concatenate((delta*(old-cand)*gate*(1-gate),dh*old*r*(1-r)),1)
            G['W']+=X.T@dw;G['b']+=dw.sum(0)
            delta=delta*gate+dh*r+dw@p['W'][3:].T
        return float((np.logaddexp(0,u)-u*y).mean())

def stream(rng,n=B):
    regime=rng.integers(2,size=(2,n))
    code=rng.integers(4,size=(T,n))
    reliability=np.where(regime[code//2,np.arange(n)],.97,.55)
    actual=(code%2)^(rng.random((T,n))>reliability)
    other=actual^(rng.random((T,n))>.80)
    aux=np.where(rng.random((T,n))<.5,1,other*2)
    return (code+4*actual+8*aux).astype('uint8'),regime.astype('uint8')

def train(i,replay=None):
    g=seed(i);rng=np.random.default_rng(g+11)
    first,table=prior(i)
    net=Adaptive(g);image=Optics(g+1)
    data={'base/state':first,'base/forecast':table}
    net.snapshot(data,'adapt/0')
    records=np.empty((STEPS,T,B),'uint8');conditions=np.empty((STEPS,2,B),'uint8')
    trace=[]
    for j in range(STEPS):
        rec,conditions[j]=stream(rng)
        if replay is not None:
            assert np.array_equal(replay[j],rec)
            rec=replay[j]
        records[j]=rec;trace.append(net.loss(rec,table[:,0]));net.step()
        if j+1 in [STEPS//2,STEPS]:net.snapshot(data,'adapt/'+str(j+1))
    data.update(records=records,conditions=conditions,loss=np.array(trace))
    x,count=panel()
    data['image/x']=x;data['image/count']=count
    image.snapshot(data,'optics/0')
    trace=[]
    for j in range(IMAGE_STEPS):
        trace.append(image.loss(x,count));image.step()
        if j+1 in [IMAGE_STEPS//2,IMAGE_STEPS]:image.snapshot(data,'optics/'+str(j+1))
    data['image/loss']=np.array(trace)
    data['image/forecast']=expit(image.forward(x)[1])
    return data

def load_fit(path,i):
    g=seed(i)
    net=Adaptive(g);image=Optics(g+1)
    with zipfile.ZipFile(path) as z:
        for obj,tag in [(net,'adapt/'+str(STEPS)),(image,'optics/'+str(IMAGE_STEPS))]:
            obj.p={k:get(z,tag+'/'+k) for k in obj.p}
        table=get(z,'base/forecast')
        grid=expit(image.forward(get(z,'image/x'))[1])
        assert np.array_equal(grid,get(z,'image/forecast'))
    return net,table,grid
if __name__=='__main__':
    i=int(sys.argv[1]);g=seed(i);dest=Path(sys.argv[2])/f'learn_{g}.zip'
    assert not dest.exists()
    start=time.monotonic();data=train(i)
    write(dest,dict(index=i,seed=g,source=source(i).name,sha256=hashlib.sha256(source(i).read_bytes()).hexdigest(),
        optics=g+1,history=g+11,width=D,hidden=H,steps=STEPS,batch=B,length=T,image_steps=IMAGE_STEPS,
        seconds=time.monotonic()-start),data)
    print(g,'trained',round(time.monotonic()-start,2),flush=True)
