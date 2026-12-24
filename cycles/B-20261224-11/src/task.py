"""One GRU and one linear output. No confidence, action-value or error-prediction head."""
import numpy as np
from scipy.special import softmax
import time,sys,zipfile,io,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261224-07'/'src'))
from mind import Weights,save
D=12
BATCH=192
STEPS=2400
ARMS=('P','F','C')
TRAIN_PRICE=np.array([.05,.20,.40,.60])
PRICE=np.array([.05,.125,.20,.30,.40,.60])
SIGMA=np.array([0.,.5,3.,5.])
EPS=.15
N=64*32
def seed(i):
    assert i in range(21)
    return 11100000+101*i if i<5 else 11200000+101*(i-5)

def get(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def record(path,meta,data):
    if path.exists():raise FileExistsError(path)
    for k,v in data.items():assert np.isfinite(v).all(),k
    save(path,{**meta,'status':'complete'},data)
def stimuli(code,price,dtype='float32'):
    x=np.zeros((7,len(code),2),dtype)
    x[:6,:,0]=2*((code[None,:].astype(int)>>np.arange(6)[:,None])%2)-1
    x[0,:,1]=1.
    x[1:6,:,0]*=.5
    x[6,:,0]=3*(price-.30);x[6,:,1]=-1.
    return x

class Agent(Weights):
    def __init__(self,g,dtype='float32'):
        self.d=D
        rng=np.random.default_rng(g)
        def w(a,b):return rng.normal(0,(2/(a+b))**.5,(a,b))
        self.init(dict(W=w(D+2,2*D),b=np.zeros(2*D),U=w(D+2,D),u=np.zeros(D),
                       V=w(D,3)*.25,v=np.zeros(3)),dtype)
    def forward(self,x,eta,grad=False):
        first,c1=self.gru(x[:1],grad=grad)
        h,c2=self.gru(x[1:],first+eta,grad)
        return first,h,c1+c2
    def output(self,h):return h@self.p['V']+self.p['v']
    def policy(self,h,n):
        p=softmax(self.output(h)[:,:n],axis=1)
        return p,(1-EPS)*p+EPS/n
    def gradient(self,h,p,q,a,adv):
        # Gradient of -advantage * log probability under the actual exploration mixture.
        k=np.arange(len(a))
        weight=(1-EPS)*p[k,a]/q[k,a]
        g=p.copy();g[k,a]-=1.
        g*=(weight*adv)[:,None]
        n=p.shape[1]
        self.g['V'][:,:n]+=h.T@g;self.g['v'][:n]+=g.sum(0)
        return g@self.p['V'][:,:n].T
    def episode(self,x,eta,truth,price,coins,arm,fixed=None):
        # Only the realized terminal balance is used by the policy update.
        _,h,trace=self.forward(x,eta,True)
        n=len(h);allrows=np.arange(n)
        p,q=self.policy(h,2 if arm=='P' else 3)
        act=(coins[0,:,None]>=np.cumsum(q,axis=1)[:,:-1]).sum(1) if fixed is None else fixed[0]
        rows=np.flatnonzero(act==2)
        final=act.copy()
        logp=np.log(q[allrows,act])
        if len(rows):
            follow,cache=self.gru(x[:1,rows],h[rows],True)
            u,v=self.policy(follow,2)
            ans=(coins[1,rows]>=v[:,0]).astype(int) if fixed is None else fixed[1][rows]
            logp[rows]+=np.log(v[np.arange(len(rows)),ans])
            final[rows]=ans
        balance=(final==truth).astype(self.dtype)
        if arm=='C':balance[rows]-=price[rows]
        # Leave-one-out, independent of this episode's sampled actions.
        adv=(balance-balance.mean())/(n-1)
        self.zero()
        delta=self.gradient(h,p,q,act,adv)
        if len(rows):delta[rows]+=self.back(self.gradient(follow,u,v,ans,adv[rows]),cache)
        self.back(delta,trace)
        packed=(act+4*final).astype('uint8')
        return packed,np.rint(balance*20).astype('int8'),float(-adv@logp)

def sample(rng,n=BATCH):
    code=rng.integers(64,size=n)
    s=rng.integers(1,4,size=n);p=rng.integers(4,size=n)
    packed=(code+64*(s-1)+256*p).astype('<u2')
    eta=rng.standard_normal((n,D),dtype='float32')
    coins=rng.random((2,n),dtype='float32')
    return packed,eta,coins
def unpack(data,noise,dtype='float32'):
    price=TRAIN_PRICE[data//256].astype(dtype)
    eta=noise.astype(dtype)*SIGMA[1+(data//64)%4,None].astype(dtype)
    return stimuli(data%64,price,dtype),eta,(data%2).astype(int),price

def fit(i,replay=None):
    g=seed(i);rng=np.random.default_rng(g+11)
    team=[Agent(g) for k in ARMS]
    out={}
    for name,obj in zip(ARMS,team):obj.snapshot(out,name+'/0')
    packed=np.zeros((STEPS,BATCH),'<u2')
    log=np.zeros((3,STEPS,BATCH),'uint8')
    balance=np.empty_like(log,dtype='int8')
    trace=np.empty((3,STEPS))
    dig=hashlib.sha256()
    for j in range(STEPS):
        rec,z,c=sample(rng)
        dig.update(z.astype('<f4').tobytes());dig.update(c.astype('<f4').tobytes())
        if replay is not None:
            assert np.array_equal(replay[j],rec)
            rec=replay[j]
        packed[j]=rec;trial=unpack(rec,z)
        for k,(name,obj) in enumerate(zip(ARMS,team)):
            log[k,j],balance[k,j],trace[k,j]=obj.episode(*trial,c,name)
            obj.step()
            if j+1 in (STEPS//2,STEPS):obj.snapshot(out,name+'/'+str(j+1))
    out.update(stimuli=packed,actions=log,terminal=balance,objective=trace)
    return out,dig.hexdigest()
def restore(z,g,arm):
    net=Agent(g)
    net.p={k:get(z,f'{arm}/{STEPS}/'+k) for k in net.p}
    return net

def testenv(g):
    return np.repeat(np.arange(64,dtype='uint8'),32),np.random.default_rng(g+21).standard_normal((N,D),dtype='float32')
def branches(net,x,h):
    logits=net.output(h)
    # All actions are chosen from the stored state before a new reading.
    choice=logits.argmax(1)
    direct=logits[:,:2].argmax(1)
    fresh=net.gru(x[:1],h)[0]
    fake=x[:1].copy();fake[:,:,0]*=-1
    false=net.gru(fake,h)[0]
    after=net.output(fresh)[:,:2].argmax(1)
    wrong=net.output(false)[:,:2].argmax(1)
    return logits,np.stack((choice,direct,after,wrong)).astype('uint8'),fresh,false

def trial(i,z):
    g=seed(i);code,noise=testenv(g)
    out={'code':code,'noise':noise}
    for arm in ARMS:
        net=restore(z,g,arm)
        scores=np.empty((4,6,N,3),'float32')
        acts=np.empty((4,6,4,N),'uint8')
        for s,sigma in enumerate(SIGMA):
            for j,price in enumerate(PRICE):
                x=stimuli(code,price)
                first,h,_=net.forward(x,noise*np.float32(sigma))
                scores[s,j],acts[s,j],fresh,false=branches(net,x,h)
                if s==2 and j==2:
                    out[arm+'/clean']=first
                    out[arm+'/decision']=h
                    out[arm+'/true_read']=fresh
                    out[arm+'/false_read']=false
                if s==0:
                    assert (acts[s,j].reshape(4,64,32)==acts[s,j].reshape(4,64,32)[:,:,:1]).all()
        out[arm+'/logits']=scores;out[arm+'/actions']=acts
        choice,direct,after,wrong=acts.transpose(2,0,1,3)
        out[arm+'/balance']=((np.where(choice==2,after,direct)==(code%2))*1000-
                              np.rint(PRICE*1000)[None,:,None]*(choice==2)).astype('<i2')
    return out

if __name__=='__main__':
    i=int(sys.argv[1]);g=seed(i);root=Path(sys.argv[2])
    path=root/f'learn_{g}.zip';test=root/f'trial_{g}.zip'
    assert not path.exists() and not test.exists()
    start=time.monotonic()
    out,checksum=fit(i)
    record(path,dict(seed=g,arms=ARMS,index=i,train=g+11,steps=STEPS,batch=BATCH,epsilon=EPS,
            sigma=SIGMA[1:].tolist(),price=TRAIN_PRICE.tolist(),noise_coins_sha256=checksum,
            seconds=time.monotonic()-start),out)
    with zipfile.ZipFile(path) as z:out=trial(i,z)
    record(test,dict(seed=g,index=i,env=g+21,arms=ARMS,sigma=SIGMA.tolist(),price=PRICE.tolist(),
            actions=['selected','direct','true_read','false_read'],main=[2,2],repeats=32),out)
    print(g,'all three policies saved',round(time.monotonic()-start,2),flush=True)
