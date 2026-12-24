"""Finite relay task. Only simulator routines see latent connectivity and physical delay."""
from pathlib import Path
import numpy as np
from scipy.special import expit
import sys,time,copy
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261224-02'/'src'))
from repeat import m,save
N=192
COST=.04
WINDOW=(0,2,0,4,0,6)
CHECKS=(120,400,1200,2400)
class Agent:
    def __init__(self,seed,dtype='float32'):
        self.g=m.Net(seed,16,dtype);self.p=m.Net(seed+1,16,dtype)
        rng=np.random.default_rng(seed+59)
        for k,d in [('V',(16,3)),('v',(3,)),('R',(16,2)),('t',(2,))]:
            self.g.p[k]=rng.normal(0,.25,d).astype(dtype) if len(d)==2 else np.zeros(d,dtype)
            for attr in ['m','s']:getattr(self.g,attr)[k]=np.zeros(d,dtype)
    def before(self,x,grad=False):
        a=np.zeros((*x.shape,2),self.g.dtype)
        a[:,:,0]=2*x-1
        h,cache=self.g.gru(a,grad=grad)
        logits,H=self.g.value(h)
        return logits,H,h,cache
    def after(self,h,y,grad=False):
        z=np.zeros((1,len(y),2),self.g.dtype)
        z[0,:,1]=2*y-1
        v,cache=self.g.gru(z,h,grad)
        return v@self.g.p['R']+self.g.p['t'],v,cache
    def pulses(self,c,record=None,draws=None,grad=False):
        h=None;last=np.zeros(c.shape[1],int);acc=[];actions=[]
        for j,cue in enumerate(c):
            z=np.stack([2*cue-1,2*last-1],axis=1).astype(self.p.dtype)
            h,mem=self.p.gru(z[None],h,grad)
            logits,H=self.p.value(h)
            if record is None:
                last=logits.argmax(1)
                if draws is not None:last=np.where(draws[0][j],draws[1][j],last)
            else:last=record[j]
            if grad:acc.append((logits,H,h,mem))
            actions.append(last)
        return np.stack(actions),acc
    def step(self):
        self.g.step();self.p.step()

def episode(rng,j,n=N):
    u=rng.integers(1,4)
    state=rng.integers(2,size=n)
    prob=np.where(state,.8,.2)
    x=(rng.random((WINDOW[j%6],n))<prob).astype(int)
    cues=rng.integers(2,size=(u,n))
    noise=rng.random(n);outcome=rng.random(n)
    # Bits 1 and 2 are the possible lamp values for a blocked and a conducting circuit.
    receipt=(state+2*(noise<.1)+4*(noise<.9)+8*(outcome<prob)+16*(outcome<.5)).astype('uint8')
    # Draw all exploration randomness with no dependence on realized actions.
    v=rng.random(n)
    dg=(rng.random(n)<.45,np.where(v<.25,0,np.where(v<.5,1,2)))
    dp=(rng.random((u,n))<.35,rng.integers(2,size=(u,n)))
    df=(rng.random(n)<.20,rng.integers(2,size=n))
    return x,cues,receipt,(dg,dp,df)

def passes(action,c,delay):
    previous=np.zeros_like(action)
    previous[delay:]=action[:-delay]
    return np.all((action^previous)==c,axis=0)

def sample(logits,draw,price=0.):
    return np.where(draw[0],draw[1],(expit(logits)-price).argmax(1))

def loss(logits,idx,w):
    i=np.arange(len(idx));l=logits[i,idx]
    d=np.zeros_like(logits)
    d[i,idx]=(expit(l)-w)/len(idx)
    return d,np.mean(np.logaddexp(0,l)-w*l)

def batch(net,x,cues,simulation=None,observed=None):
    assert (simulation is None)!=(observed is None)
    g,p=net.g,net.p
    g.zero();p.zero()
    L,H,h,c=net.before(x,True)
    if observed is None:
        delay,receipt,(dg,dp,df)=simulation
        gate=sample(L,dg,[0,0,COST])
        y=np.zeros_like(gate);end=gate.copy()
        log=np.zeros_like(cues)
    else:
        gate,log,y,end,w=observed
        dp=None
    use=gate==2
    if use.any():
        a,acc=net.pulses(cues[:,use],log[:,use] if observed is not None else None,
                         None if dp is None else (dp[0][:,use],dp[1][:,use]),True)
        if observed is None:
            log[:,use]=a
            connected=passes(a,cues[:,use],delay)&((receipt[use]&1)==1)
            y[use]=(receipt[use]>>(1+connected.astype(int)))&1
        after,v,cache=net.after(h[use],y[use],True)
        if observed is None:end[use]=sample(after,(df[0][use],df[1][use]))
    if observed is None:w=((receipt>>(3+end))&1).astype(int)
    d,total=loss(L,gate,w)
    dh=g.dvalue(h,H,d)
    if use.any():
        d,value=loss(after,end[use],w[use])
        total+=value
        g.g['R']+=v.T@d;g.g['t']+=d.sum(0)
        dh[use]+=g.back(d@g.p['R'].T,cache)
        later=0.
        for j in reversed(range(len(acc))):
            l,B,z,mem=acc[j]
            d,value=loss(l,a[j],w[use])
            total+=value
            later=p.back(later+p.dvalue(z,B,d),mem)
    g.back(dh,c)
    return (gate,log,y,end,w),total

def bits(x,n):
    return (x[None,:]>>np.arange(n)[:,None])&1
def code(x):
    return (1<<np.arange(len(x)))@x
def pack(x,c,obs):
    gate,a,y,end,w=obs
    # Unrequested cues are omitted and never shown to the observer.
    return (code(x)+(gate<<6)+((code(c)*(gate==2))<<8)+(code(a)<<11)+(y<<14)+(end<<15)+(w<<16)).astype('uint32')
def unpack(record,n,length):
    r=record.astype(int)
    return bits(r,n),bits(r>>8,length),((r>>6)&3,bits(r>>11,length),(r>>14)&1,(r>>15)&1,(r>>16)&1)

def snap(nets,prefix,arrays):
    for name,net in zip(('agent','observer'),nets):
        for k,sub in [('g',net.g),('p',net.p)]:
            for field,v in sub.p.items():arrays[f'{prefix}/{name}/{k}/{field}']=v.copy()
def phase(nets,stage,base,out):
    dest=out/f'{stage}_{base}.zip'
    if dest.exists():raise FileExistsError(dest)
    delay=2 if stage=='changed' else 1
    seed=base+(11 if stage=='initial' else 12)
    total=2100 if stage=='initial' else 2400
    rng=np.random.default_rng(seed)
    receipts=np.empty((total,N),'uint8')
    logs=np.empty((total,N),'uint32')
    lengths=np.empty(total,'uint8')
    arrays={}
    start=time.monotonic()
    for j in range(total):
        x,c,r,draws=episode(rng,j)
        receipts[j]=r;lengths[j]=len(c)
        obs,_=batch(nets[0],x,c,simulation=(delay,r,draws))
        logs[j]=pack(x,c,obs)
        xx,cc,oo=unpack(logs[j],len(x),len(c))
        batch(nets[1],xx,cc,observed=oo)
        for net in nets:net.step()
        if stage!='initial' and j+1 in CHECKS[:-1]:snap(nets,str(j+1),arrays)
    snap(nets,'final',arrays)
    for v in arrays.values():assert np.isfinite(v).all()
    if stage=='initial':
        for name,net in zip(('agent','observer'),nets):
            for k,sub in [('g',net.g),('p',net.p)]:
                for opt in ('m','s'):
                    for field,v in getattr(sub,opt).items():arrays[f'adam/{name}/{k}/{opt}/{field}']=v
    arrays.update(log=logs,receipt=receipts,lengths=lengths)
    save(dest,dict(stage=stage,base=base,seed=seed,delay=delay,steps=total,batch=N,seconds=time.monotonic()-start),arrays)
    print(dest.name,'complete',flush=True)
def run(i,out):
    assert 0<=i<10
    base=4100000+101*i
    nets=[Agent(base),Agent(base+2)]
    phase(nets,'initial',base,out)
    phase(copy.deepcopy(nets),'changed',base,out)
    phase(nets,'stable',base,out)
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
