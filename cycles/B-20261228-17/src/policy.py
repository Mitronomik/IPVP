"""One history per instrument. Generic policy practice has no IPVP object, parent or test data."""
import numpy as np
from cohort import *
sys.path.insert(0,str(OLD/'src'))
from apparatus import read,save,digest,same
from scipy.special import expit
K=7
PRICES=np.array([0.,0.,.02,.08,.08,.08,.08])
H=5
DIM=6*H+H+H+6
GEN=32
POP=48
TASKS=12
LEN=88
ELITE=9
ALPHA=.50
class History:
    def __init__(self,prior,price,seen):
        self.last=prior.copy()
        self.smooth=prior.copy()
        self.best=prior.copy()
        self.gap=np.zeros_like(prior)
        self.unused=(~seen).astype(float)
        self.price=price
    def features(self):
        return np.stack(((self.last-.22)*6,(self.smooth-.22)*6,(self.best-.22)*6,
                         np.log1p(self.gap)/4,self.unused,self.price*9),axis=-1)
    def feed(self,a,l):
        key=tuple(np.indices(a.shape))+(a,)
        self.gap+=1
        self.last[key]=l
        self.smooth[key]+=ALPHA*(l-self.smooth[key])
        self.best[key]=np.minimum(self.best[key],self.smooth[key])
        self.gap[key]=0
        self.unused[key]=0
def mlp(x,p):
    # First dimension indexes candidate weights. Lower score is preferred.
    z=x.reshape(p.shape[0],-1,6)
    hidden=np.tanh(z@p[:,:6*H].reshape(-1,6,H)+p[:,None,6*H:7*H])
    score=hidden@p[:,7*H:8*H,None]+z@p[:,8*H:,None]
    return score.reshape(x.shape[:-1])
def practice(rng,p):
    # Generic restless instruments, not synchronized at any change point.
    n=TASKS
    prices=rng.uniform(.005,.106,(n,K))
    live=rng.random((n,K))<.32
    # Slot 1 is the outside option. Each task also has a currently familiar instrument.
    live[:,2]=True;prices[:,2]=rng.uniform(.01,.055,n)
    prices[:,1]=0.
    known=rng.random((n,K))<.26
    known[:,1:3]=True
    floor=rng.uniform(.073,.123,(n,K))
    dead=rng.choice([.25,.36,.41],size=(n,K))
    prior=np.where(known,np.where(live,floor,dead)+prices,.25)
    prior[:,1]=.25
    fail=rng.uniform(.015,.095,(n,K));recover=rng.uniform(.006,.065,(n,K))
    def tile(x):return np.broadcast_to(x,(len(p),n,K))
    hist=History(tile(prior),tile(prices),tile(known))
    total=np.zeros((len(p),n))
    charged=rng.random((n,K))<.80
    for t in range(LEN):
        noise=rng.normal(0,.026,(n,K))
        true=np.maximum(.035,np.where(live,floor,dead)+noise)
        first=charged & (hist.unused==1)
        losses=np.where(first,.25,true)+prices
        losses[:,:,1]=.25
        decision=mlp(hist.features(),p).argmin(2)
        pay=np.take_along_axis(losses,decision[:,:,None],axis=-1)[:,:,0]
        total+=pay
        hist.feed(decision,pay)
        live^=(rng.random((n,K))<np.where(live,fail,recover))
    return total/LEN
def train(seed):
    rng=np.random.default_rng(seed+19)
    mean=np.zeros(DIM);sd=np.full(DIM,.52)
    batches=[];outcomes=[];centres=[]
    for epoch in range(GEN):
        p=rng.normal(mean,sd,size=(POP,DIM))
        p[0]=mean
        losses=practice(rng,p)
        elite=p[losses.mean(axis=1).argsort(kind='stable')[:ELITE]]
        mean=.25*mean+.75*elite.mean(0)
        sd=np.maximum(.045,.35*sd+.65*elite.std(axis=0))
        batches.append(p);outcomes.append(losses);centres.append(mean.copy())
    return dict(candidates=np.array(batches),practice=np.array(outcomes),centres=np.array(centres),policy=mean)
class Continued:
    """Preserve all three old scores. Add four methods with uninformative initial losses."""
    def __init__(self,params,rng,n):
        def tile(a):return np.repeat(a[None],n,axis=0)
        self.par={k:tile(v) for k,v in params.items()}
        w=self.par['W']
        self.par['W']=np.concatenate([w,tile(rng.normal(0,np.sqrt(2/(7+12)),(4,12)))],axis=1)
        self.m={k:np.zeros_like(v) for k,v in self.par.items()}
        self.v={k:np.zeros_like(v) for k,v in self.par.items()}
        self.step=0
        self.offset=np.zeros((n,K))
        self.offset[:,3:]=.25-self.values()[:,3:]
    def values(self):
        p=self.par
        self.hidden=np.tanh(p['W']+p['b'][:,None,:])
        return (self.hidden@p['V'])[:,:,0]+p['v']+self.offset
    def feed(self,a,cost,q):
        self.step+=1
        idx=np.arange(len(a))
        diff=q[idx,a]-cost
        h=self.hidden[idx,a]
        g={'v':diff[:,None],'V':(h*diff[:,None])[:,:,None]}
        g['b']=self.par['V'][:,:,0]*diff[:,None]*(1-h*h)
        g['W']=np.zeros_like(self.par['W'])
        g['W'][idx,a]=g['b']
        lr=.005*np.sqrt(1-.999**self.step)/(1-.9**self.step)
        for k,r in g.items():
            self.m[k]=.9*self.m[k]+.1*r
            self.v[k]=.999*self.v[k]+.001*r*r
            self.par[k]-=lr*self.m[k]/(np.sqrt(self.v[k])+1.e-8)
