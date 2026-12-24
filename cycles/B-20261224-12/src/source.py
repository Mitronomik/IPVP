"""Hidden source failures. All prices are simulated points."""
from pathlib import Path
import numpy as np
import sys,hashlib,io,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'B-20261224-11'
sys.path.insert(0,str(OLD/'src'))
import task as old
from task import get,record
from mind import Weights
D=12
FEE=.06
STEPS,BATCH,T=1400,96,16
WORLD,N,L=1024,8192,96
def seed(i):
    assert i in range(16)
    return 12000000+101*i
def vintage(i):return 11300000+101*i
def prior(i):
    g=vintage(i)
    with zipfile.ZipFile(OLD/f'confirm/artifacts/learn_{g}.zip') as z:return old.restore(z,g,'V')

def legacy(i):
    v=prior(i);g=vintage(i)
    with zipfile.ZipFile(OLD/f'confirm/artifacts/trial_{g}.zip') as src:
        code=get(src,'code');eta=get(src,'noise')*np.float32(3)
        ref=get(src,'V/actions')[2,2]
    n=len(code);x=old.stimuli(code,.20)
    _,h,_=v.forward(x,eta)
    logits,acts,_,_=old.branches(v,x,h)
    assert np.array_equal(ref,acts)
    # The native computation starts with zeros regardless of past observations.
    rng=np.random.default_rng(seed(i)+1)
    truth=rng.integers(2,size=(24,n),dtype='uint8')
    unif=rng.random(n,dtype='float32')
    data=dict(code=code,noise=eta,uniform=unif,truth=truth,native=acts,logits=logits)
    for k,p in [('ok',.98),('bad',.50)]:
        shown=truth.copy()
        if k=='bad':shown[[16,17,19,21]]^=1
        data[k+'/shown']=shown
        history=np.ones((48,n,2),'float32')
        history[::2,:,0]=2.*shown-1
        history[1::2,:,0]=2.*truth-1
        carry=v.gru(history)[0]
        u=v.gru(x[:1],carry)[0]
        state=v.gru(x[1:],u+eta)[0]
        data[k+'/carry']=carry
        data[k+'/continuous']=old.branches(v,x,state)[1]
        z=acts
        data[k+'/answer']=np.where(z[0]==2,np.where(unif<p,z[2],z[3]),z[1])
    return data

def bank(i,k):
    rng=np.random.default_rng(seed(i)+k)
    code=rng.integers(64,size=N,dtype='uint8')
    eta=rng.standard_normal((N,D),dtype='float32')*np.float32(3)
    v=prior(i)
    x=old.stimuli(code,.2)
    scores=v.output(v.forward(x,eta)[1])[:,:2]
    return dict(code=code,eta=eta,score=scores.max(1).copy(),private=scores.argmax(1).astype('uint8'),raw=scores.copy())

class Strategy(Weights):
    # Three memory inputs for previous action, one for its outcome, one for current private value.
    def __init__(self,g,dtype='float32'):
        self.d=D
        rng=np.random.default_rng(g)
        def w(a,b):return rng.normal(0,(2/(a+b))**.5,(a,b))
        self.init(dict(W=w(D+5,2*D),b=np.zeros(2*D),U=w(D+5,D),u=np.zeros(D),V=w(D,3)*.25,v=np.zeros(3)),dtype)
    def forward(self,x,h,grad=False):
        state,cache=self.gru(x[None],h,grad)
        return state,state@self.p['V']+self.p['v'],cache
    def backward(self,d,cache):
        (X,Y,z,r,g),=cache
        P=self.p
        h=X[:,5:]
        du=d*(1-z)*(1-g*g)
        self.g['U']+=Y.T@du;self.g['u']+=du.sum(0)
        dy=du@P['U'][5:].T
        dg=np.hstack((d*(h-g)*z*(1-z),dy*h*r*(1-r)))
        self.g['W']+=X.T@dg;self.g['b']+=dg.sum(0)
        return d*z+dy*r+dg@P['W'][5:].T
    def loss(self,states,values,caches,chosen,returns):
        # Half squared error for realized actions. Treat history as observations.
        self.zero()
        n,b=chosen.shape
        idx=(np.arange(n)[:,None],np.arange(b)[None,:],chosen)
        residual=values[idx]-returns
        dq=np.zeros_like(values)
        dq[idx]=residual/(n*b)
        self.g['V']+=states.reshape(-1,D).T@dq.reshape(-1,3)
        self.g['v']+=dq.sum(axis=(0,1))
        delta=dq@self.p['V'].T
        carry=0
        for t in reversed(range(n)):carry=self.backward(delta[t]+carry,caches[t])
        return .5*np.mean(residual**2)
def first(n,dtype='float32'):return np.zeros((n,D),dtype),np.zeros((n,5),dtype)
def current(x,score):x[:,0]=4*(score-.75)
def feedback(x,act,hit):
    x[:,1:4]=0
    x[np.arange(len(x)),1+act]=1
    x[:,4]=2.*hit-1
def world_score(act,ok):return ok.astype('int16')*100-6*(act!=0)
def correct(mem):
    return mem['private']==mem['code']%2
def update(digest,*data):
    for x in data:digest.update(x.tobytes())
def train(i):
    g=seed(i);rng=np.random.default_rng(g+20)
    agent=Strategy(g)
    out={}
    agent.snapshot(out,'weights/0')
    bank0=bank(i,10)
    out.update({'input/'+k:a for k,a in bank0.items()})
    own=correct(bank0)
    h,x=first(BATCH)
    options=np.array([.50,.70,.85,.98])
    prob=rng.choice(options,(BATCH,2))
    digest=hashlib.sha256();update(digest,prob)
    log=np.empty((STEPS,T,BATCH),'uint8');loss=np.empty(STEPS,'float64')
    k=np.arange(BATCH)
    for step in range(STEPS):
        ix=rng.integers(N,size=(T,BATCH),dtype='uint16')
        switch=rng.random((T,BATCH,2),dtype='float32')
        fresh=rng.choice(options,(T,BATCH,2))
        draw=rng.random((T,BATCH,2),dtype='float32')
        coins=rng.random((T,BATCH),dtype='float32')
        update(digest,ix,switch,fresh,draw,coins)
        caches=[]
        states=np.empty((T,BATCH,D),'float32')
        values=np.empty((T,BATCH,3),'float32')
        actions=np.empty((T,BATCH),'uint8')
        earned=np.empty((T,BATCH),'float32')
        for t in range(T):
            prob=np.where(switch[t]<.04,fresh[t],prob)
            current(x,bank0['score'][ix[t]])
            h,q,c=agent.forward(x,h,True)
            states[t]=h;values[t]=q;caches.append(c)
            act=np.where(coins[t]<.25,(12*coins[t]).astype(int),q.argmax(1))
            actions[t]=act
            actual=np.column_stack([own[ix[t]],draw[t]<prob])
            ok=actual[k,act]
            earned[t]=world_score(act,ok).astype('float32')/100
            feedback(x,act,ok)
            log[step,t]=act+4*ok
        loss[step]=agent.loss(states,values,caches,actions,earned)
        agent.step()
        if step+1 in (STEPS//2,STEPS):agent.snapshot(out,'weights/'+str(step+1))
    out.update(log=log,loss=loss,last_state=h,last_feedback=x)
    return out,digest.hexdigest()
def restore(i,out):
    obj=Strategy(seed(i))
    obj.p={k:out[f'weights/{STEPS}/'+k] for k in obj.p}
    return obj
