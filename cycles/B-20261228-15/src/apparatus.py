"""One signal path, three identical displays. Primary generators and controllers."""
import hashlib,io,os,json,sys,zipfile
from pathlib import Path
import numpy as np
from scipy.special import softmax,expit
ROOT=Path(__file__).resolve().parents[1]
STEPS=2000
B=128
N=1024
EPS=.15
COST=.003
ARMS=['linked','shifted']
def seed(i):
    assert 0<=i<21
    return 15100000+101*i if i<5 else 15200000+101*(i-5)
def save(file,meta,arrays):
    temp=file.with_suffix('.partial')
    assert not file.exists()
    with zipfile.ZipFile(temp,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        def put(name,b):
            item=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            z.writestr(item,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
        put('metadata.json',json.dumps(meta,sort_keys=True,indent=2).encode())
        for name,v in sorted(arrays.items()):
            assert np.isfinite(v).all(),name
            f=io.BytesIO();np.save(f,v,allow_pickle=False);put(name+'.npy',f.getvalue())
    os.link(temp,file);temp.unlink()
def read(file):
    with zipfile.ZipFile(file) as z:
        return json.loads(z.read('metadata.json')),{k[:-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False) for k in z.namelist() if k.endswith('.npy')}
def same(left,right):
    assert left.keys()==right.keys()
    for k,v in left.items():
        w=right[k]
        assert v.dtype==w.dtype and v.shape==w.shape and v.tobytes()==w.tobytes(),k
def digest(d,*args):
    for x in args:d.update(np.ascontiguousarray(x).tobytes())
def key_for(g):return np.random.default_rng(g+5).permutation(3).astype('int8')
def panel(rng,n,L,key,mode):
    desired=rng.integers(3,size=(n,L))
    if mode=='short':
        for j in range(1,L):desired[:,j]=(desired[:,j-1]+1+rng.integers(2,size=n))%3
        assert np.all(desired[:,1:]!=desired[:,:-1])
    elif mode=='repeat':desired[:,1]=desired[:,0]
    else:assert mode=='free'
    cue=rng.integers(3,size=(n,L))
    target=key[cue]
    direction=2*rng.integers(2,size=(n,L,1))-1
    cards=(target[:,:,None]+direction*(np.arange(3)-desired[:,:,None]))%3
    return cue.astype('int8'),cards.astype('int8'),desired.astype('int8')
def batch(rng,key):
    cue,cards,target=panel(rng,B,3,key,'short')
    length=rng.choice([1,2,3],size=B,p=[.5,.3,.2])
    x=rng.uniform(-2,2,B)
    bias=rng.integers(2,size=B)
    opened=rng.random(B)>=.20
    mock=rng.random(B)<.5
    noise=rng.random(B)<.1
    dark=bias^noise
    coins=rng.random((B,3))
    return cue,cards,target,length,x,bias,opened,mock,noise,dark,coins
def features(x,z,sign):
    # All panels are perfect copies. Retain one per time point.
    return np.column_stack((x,x+1,z,z+sign))
def observe(x,bias,reverse,mock):
    y=x-bias
    z=np.where(reverse,-y+bias,np.where(mock,-x,x))
    return features(x,z,np.where(reverse,-1.,1.))
class Perceptron:
    def __init__(self,rng,k,h):
        self.p=dict(W=rng.normal(0,(2/(k+h))**.5,(k,h)),b=np.zeros(h),
                    V=rng.normal(0,h**-.5,h),v=np.zeros(1))
        self.m={};self.s={};self.i=0
    def forward(self,x):
        h=np.tanh(x@self.p['W']+self.p['b'])
        return h@self.p['V']+self.p['v'],(x,h)
    def back(self,cache,dy):
        x,h=cache
        dz=dy[:,None]*self.p['V']*(1-h*h)
        self.g=dict(W=x.T@dz,b=dz.sum(0),V=h.T@dy,v=np.array([dy.sum()]))
    def update(self):
        self.i+=1;lr=.005*np.sqrt(1-.999**self.i)/(1-.9**self.i)
        for k,r in self.g.items():
            self.m[k]=.9*self.m.get(k,0.)+.1*r
            self.s[k]=.999*self.s.get(k,0.)+.001*r*r
            self.p[k]-=lr*self.m[k]/(np.sqrt(self.s[k])+1e-8)
    def snapshot(self,out,prefix):
        for k,v in self.p.items():out[prefix+'/'+k]=v.copy()
class Policy(Perceptron):
    def __init__(self,rng):
        super().__init__(rng,6,24)
        self.p['stop']=np.array([-2.])
        one=np.eye(3)
        self.all=np.column_stack((one.repeat(3,0),np.tile(one,(3,1))))
    def table(self):
        y,cache=self.forward(self.all)
        return np.append(y,self.p['stop']),cache
    def actions(self,cue,cards,length,coins=None):
        # Shared local function only. No path, wiring key, correct-route flag or true Y enters it.
        values,cache=self.table()
        n,L=cue.shape
        acts=np.full((n,L),-1,'int8')
        alive=np.ones(n,bool)
        history=[]
        for j in range(L):
            live=alive&(length>j)
            idx=np.full((n,4),9,'int8')
            idx[:,:3]=3*cue[:,j,None]+cards[:,j,:]
            logits=values[idx]
            if coins is None:a=logits.argmax(1)
            else:
                pi=softmax(logits,axis=1);mix=(1-EPS)*pi+EPS/4
                a=(coins[:,j,None]>=np.cumsum(mix,axis=1)[:,:3]).sum(1)
                history.append((idx,pi,mix,a,live))
            acts[live,j]=a[live]
            alive=live&(a!=3)
        return acts,(cache,history)
    def gradient(self,keep,reward):
        cache,history=keep
        grad=np.zeros(10);loss=0.
        for idx,p,mix,a,live in history:
            at=np.arange(len(a)),a
            x=reward*live/len(a)
            loss-=np.log(mix[at])@x
            y=p.copy();y[at]-=1
            y*=((1-EPS)*p[at]/mix[at]*x)[:,None]
            grad+=np.bincount(idx.ravel(),weights=y.ravel(),minlength=10)
        self.back(cache,grad[:9])
        self.g['stop']=grad[-1:].copy()
        return loss
class Forecast(Perceptron):
    def __init__(self,rng):super().__init__(rng,4,32)
    def prob(self,x):return expit(self.forward(x)[0])
    def gradient(self,x,d):
        raw,cache=self.forward(x);p=expit(raw)
        self.back(cache,(p-d)/len(p))
        return p,np.mean(np.logaddexp(0.,raw)-d*raw),cache[1]
def agents(g):
    r=np.random.default_rng(g)
    return Policy(r),Forecast(r)
def restore(g,w,arm):
    pair=agents(g)
    for name,obj in zip(['policy','forecast'],pair):
        for k in obj.p:obj.p[k]=w[f'{arm}/{name}/{STEPS}/{k}'].copy()
    return pair
def encode(act):
    return ((act.astype(int)+1)@np.array([1,5,25])).astype('uint8')
def decode(a):
    return ((a.astype(int)[...,None]//np.array([1,5,25]))%5-1).astype('int8')
def fit(g):
    rng=np.random.default_rng(g+11);key=key_for(g)
    models={k:agents(g) for k in ARMS}
    out={'key':key}
    streams=hashlib.sha256()
    for arm,team in models.items():
        for label,obj in zip(['policy','forecast'],team):obj.snapshot(out,arm+'/'+label+'/0')
        out[arm+'/actions']=np.empty((STEPS,B),'uint8')
        out[arm+'/p']=np.empty((STEPS,B),'float32')
        out[arm+'/trace']=np.empty((STEPS,7))
    out['events']=np.empty((STEPS,B),'uint8')
    for s in range(STEPS):
        row=batch(rng,key)
        digest(streams,*row)
        cue,cards,goal,length,x,bias,opened,mock,noise,dark,coins=row
        out['events'][s]=bias+2*dark+4*opened+8*mock+16*length
        for arm,(policy,forecast) in models.items():
            acts,keep=policy.actions(cue,cards,length,coins)
            spent=((acts>=0)&(acts<3)).sum(1)
            complete=spent==length
            found=complete&((acts==goal)|(acts==-1)).all(1)&opened
            data=observe(x,bias,found,complete&mock)
            d=dark if arm=='linked' else np.roll(dark,1)
            p,ce,hidden=forecast.gradient(data,d)
            reward=.25-(p-d)**2-COST*spent
            obj=policy.gradient(keep,reward)
            out[arm+'/actions'][s]=encode(acts)
            out[arm+'/p'][s]=p
            out[arm+'/trace'][s]=[found.mean(),complete.mean(),spent.mean(),reward.mean(),ce,obj,((p-d)**2).mean()]
            if s+1 in (1,1000,STEPS):
                out[arm+f'/hidden/{s+1}']=hidden
                out[arm+f'/codes/{s+1}']=policy.table()[0]
            for label,model in zip(['policy','forecast'],[policy,forecast]):
                model.update()
                if s+1 in (1000,STEPS):model.snapshot(out,arm+'/'+label+'/'+str(s+1))
    return dict(seed=g,stream=streams.hexdigest(),generator=g+11,steps=STEPS,batch=B,eps=EPS,cost=COST),out
