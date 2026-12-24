"""One GRU with terminal payoff and real probe costs. No intrinsic reward or action overrides."""
from pathlib import Path
import numpy as np
from scipy.special import softmax
import sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261224-02'/'src'))
from repeat import m,save
H=8
N=192
STEPS=1800
POINTS=(0,100,400,900,STEPS)
ROLES=('active','independent','observer')
LOW=.04
HIGH=.32

class Net(m.Net):
    def __init__(self,seed,dtype='float32'):
        self.d=d=16;self.dtype=dtype
        rng=np.random.default_rng(seed)
        def w(a,b):return rng.normal(0,(2/(a+b))**.5,(a,b)).astype(dtype)
        def z(n):return np.zeros(n,dtype)
        self.p=dict(W=w(d+3,2*d),b=z(2*d),U=w(d+3,d),u=z(d),
                    F=w(d,d),f=z(d),V=w(d,5),v=z(5))
        self.p['b'][:d]=1.
        self.m={k:np.zeros_like(v) for k,v in self.p.items()}
        self.s={k:np.zeros_like(v) for k,v in self.p.items()}
        self.i=0
    def backward_cell(self,g,cache):
        p=self.p;D=self.g
        X,Y,z,r,t=cache[0]
        h=X[:,3:]
        a=g*(1-z)*(1-t*t)
        D['U']+=Y.T@a;D['u']+=a.sum(0)
        b=a@p['U'][3:].T
        c=np.concatenate((g*(h-t)*z*(1-z),b*h*r*(1-r)),1)
        D['W']+=X.T@c;D['b']+=c.sum(0)
        return g*z+b*r+c@p['W'][3:].T
    def advance(self,h,prev,signal,price,terminal=False,grad=False):
        x=np.stack([(prev==2).astype(int)-(prev==1).astype(int),signal,
                    (price-LOW)*2/(HIGH-LOW)-1 if not terminal else np.zeros(len(prev))],1)
        h,cache=self.gru(x[None].astype(self.dtype),h,grad)
        logits,F=self.value(h)
        return h,logits[:,3:] if terminal else logits[:,:3],(h,F,cache)

def encode(x):return ((1<<np.arange(H,dtype='uint32'))@x.astype('uint32'))
def bits(w,n=H):
    return ((w[None,:]>>np.arange(n)[:,None])&1).astype(int)
def sample_world(rng,n=N):
    goal,z=rng.integers(2,size=(2,n))
    sensor=np.minimum((rng.random(n)*2.5).astype(int)+1,3)%3 # 1,2,0 with masses .4,.4,.2
    given=rng.random(n)<.2
    available=rng.random((H,n))<.5
    prices=rng.random((H,n))<.2
    uniforms=rng.random((H+1,n))
    world=(goal+2*z+4*sensor+16*given+32*encode(available)+8192*encode(prices)).astype('uint32')
    return world,uniforms
def decode_world(w):
    return (w&1).astype(int),((w>>1)&1).astype(int),((w>>2)&3).astype(int),((w>>4)&1).astype(int),bits(w>>5),bits(w>>13)
def pack(action,read,given,symbol,decision,win):
    a=encode(action&1)+256*encode(action>>1)
    return (a+65536*encode(read)+(given<<24)+((symbol*((given+read.sum(0))>0))<<25)+(decision<<26)+(win<<27)).astype('uint32')
def unpack(w):
    x=w.astype(int)
    return bits(x)+2*bits(x>>8),bits(x>>16),(x>>24)&1,(x>>25)&1,(x>>26)&1,(x>>27)&1

def act(logits,u):
    probs=softmax(logits,axis=1)
    return (u[:,None]>=np.cumsum(probs[:,:-1],axis=1)).sum(1)

def train_batch(net,prices,world=None,independent=False,tape=None,observer=False,fixed_adv=None):
    """For replay supply only prices and the actually seen log, including the terminal reinforcement."""
    assert (world is None)!=(tape is None)
    n=prices.shape[1];idx=np.arange(n)
    if world is not None:
        goal,external,sensor,given,available,u=world
        symbol=external if independent else goal
        actions=np.zeros((H,n),int);read=np.zeros_like(actions)
    else:actions,read,given,symbol,decision,win=unpack(tape)
    h=None;prev=np.zeros(n,int);signal=given*(2*symbol-1)
    saved=[]
    for j in range(H):
        h,l,c=net.advance(h,prev,signal,prices[j],grad=True)
        saved.append((l,c))
        if world is not None:
            actions[j]=act(l,u[j])
            read[j]=available[j]*(sensor==actions[j])*(actions[j]!=0)
        prev=actions[j];signal=read[j]*(2*symbol-1)
    h,l,c=net.advance(h,prev,signal,None,True,True)
    saved.append((l,c))
    if world is not None:
        decision=act(l,u[H])
        win=(decision==goal).astype(int)
        tape=pack(actions,read,given,symbol,decision,win)
    # Terminal payoff less only those costs that the current action can affect.
    returns=np.zeros((H+1,n),net.dtype)
    returns[H]=win
    for j in range(H-1,-1,-1):returns[j]=returns[j+1]-prices[j]*(actions[j]!=0)
    advantage=returns-(returns.sum(1,keepdims=True)-returns)/(n-1)
    if fixed_adv is not None:advantage=fixed_adv
    net.zero();later=0.;loss=0.
    for j in range(H,-1,-1):
        a=decision if j==H else actions[j]
        l,(h,F,cache)=saved[j]
        if observer:
            err=l[idx,a]-returns[j]
            loss+=.5*np.mean(err**2)
            grad=np.zeros_like(l);grad[idx,a]=err/n
        else:
            pred=softmax(l,axis=1)
            loss-=np.mean(np.log(np.maximum(pred[idx,a],1e-30))*advantage[j])
            pred[idx,a]-=1
            grad=pred*(advantage[j,:,None]/n)
        dl=np.zeros((n,5),net.dtype)
        if j==H:dl[:,3:]=grad
        else:dl[:,:3]=grad
        later=net.backward_cell(later+net.dvalue(h,F,dl),cache)
    return tape,loss,advantage

def snap(nets,j,arrays):
    for role,net in zip(ROLES,nets):
        for k,v in net.p.items():
            assert np.isfinite(v).all()
            arrays[f'{role}/{j}/{k}']=v.copy()
def run(i,dest):
    assert i in range(12)
    seed=5100000+i*101
    path=dest/f'search_{seed}.zip'
    if path.exists():raise FileExistsError(path)
    nets=[Net(seed),Net(seed),Net(seed+1)]
    arrays={};snap(nets,0,arrays)
    rng=np.random.default_rng(seed+11)
    records=np.empty((3,STEPS,N),'uint32')
    start=time.monotonic()
    for j in range(STEPS):
        w,u=sample_world(rng)
        goal,z,s,g,avail,high=decode_world(w)
        price=np.where(high,HIGH,LOW)
        records[0,j]=w
        world=(goal,z,s,g,avail,u)
        for k in (0,1):
            records[1+k,j]=train_batch(nets[k],price,world=world,independent=k==1)[0]
        train_batch(nets[2],price,tape=records[1,j],observer=True)
        for net in nets:net.step()
        if j+1 in POINTS:snap(nets,j+1,arrays)
    arrays.update(receipt=records[0],active_log=records[1],independent_log=records[2])
    save(path,dict(seed=seed,index=i,observer=seed+1,world=seed+11,steps=STEPS,batch=N,
                   seconds=time.monotonic()-start),arrays)
    print(path.name,'complete',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
