"""One paid probe, three buttons. Only the agent's observed transitions enter learning."""
import time,sys
from pathlib import Path
import numpy as np
from scipy.special import expit
from repeat import m,save
ORD=np.array([[0,1,2],[1,2,0],[2,0,1],[0,2,1],[2,1,0],[1,0,2]])
N=256
STEPS=3000
COST=.03

class Agent(m.Net):
    def __init__(self,seed,kind,dtype='float32'):
        assert kind in ('seq','split')
        self.split=kind=='split'
        d=self.d=16
        self.dtype=dtype
        rng=np.random.default_rng(seed)
        def w(a,b):
            return rng.normal(0,(2/(a+b))**.5,(a,b)).astype(dtype)
        def z(n):return np.zeros(n,dtype=dtype)
        k=2 if self.split else 4
        self.p=dict(W=w(d+7,2*d),b=z(2*d),U=w(d+7,d),u=z(d),
                    F=w(d,d),f=z(d),V=w(d,2),v=z(2),R=w(d,k),t=z(k))
        self.p['b'][:d]=1.
        self.m={k:np.zeros_like(v) for k,v in self.p.items()}
        self.s={k:np.zeros_like(v) for k,v in self.p.items()}
        self.i=0
    def back(self,delta,cache):
        P=self.p; G=self.g
        for X,Y,z,r,g in reversed(cache):
            h=X[:,7:]
            du=delta*(1-z)*(1-g*g)
            G['U']+=Y.T@du; G['u']+=du.sum(0)
            dy=du@P['U'][7:].T
            dz=delta*(h-g)*z*(1-z)
            dr=dy*h*r*(1-r)
            dw=np.concatenate((dz,dr),1)
            G['W']+=X.T@dw; G['b']+=dw.sum(0)
            delta=delta*z+dy*r+dw@P['W'][7:].T
        return delta
    def before(self,b,s,A,o,mask='',delay=0,grad=False):
        n=len(b)
        x=np.zeros((n,3,7),self.dtype)
        x[:,:,:3]=np.eye(3)
        x[:,:,3]=2*A-1
        if mask!='background':x[:,:,4]=2*b[:,None]-1
        x[:,:,5]=2*(np.arange(3)==s[:,None])-1
        if self.split:x=x.reshape(1,n*3,7)
        else:x=x[np.arange(n)[:,None],ORD[o]].transpose(1,0,2)
        if delay:x=np.pad(x,((0,delay),(0,0),(0,0)))
        h,c=self.gru(x,grad=grad)
        H=self.value(h)[1]
        l=H@self.p['R']+self.p['t']
        if self.split:
            l=l.reshape(n,3,2)
            l=np.column_stack((l[:,:,0],l[:,:,1].mean(1)))
        return l,h,H,c
    def after(self,h,a,y,mask='',grad=False):
        n=len(a)
        x=np.zeros((1,n,7),self.dtype)
        if mask!='button':x[0,:,:3]=np.eye(4)[a,:3]
        if mask!='response':x[0,:,6]=(2*y-1)*(a!=3)
        if self.split:
            S=h.reshape(n,3,self.d)
            h=S.mean(1)
            if mask!='button':
                take=a!=3
                h[take]=S[take,a[take]]
        v,c=self.gru(x,h,grad)
        L,H=self.value(v)
        return L,v,H,c

def world(rng,n):
    b,s,j,o=[rng.integers(k,size=n) for k in (2,3,4,3)]
    A=b[:,None]^(np.arange(3)==j[:,None])
    mode=rng.integers(2,size=n)
    return (b,s,A,o),(mode,rng.random(n)<.5,rng.integers(4,size=n),
          rng.random(n)>=.85,rng.random(n)<.25,rng.integers(2,size=n),rng.random(n))

def batch(net,inputs,env=None,observed=None):
    assert (env is None)!=(observed is None)
    b,s,A,o=inputs
    n=len(b);idx=np.arange(n)
    l,h,H,c=net.before(*inputs,grad=True)
    if env is not None:
        mode,e,r,noise,f,t,u=env
        a=np.where(e,r,np.argmax(expit(l)-[COST,COST,COST,0],1))
        y=np.where(a==3,0,np.where(mode,A[idx,a%3],b)^noise)
    else:a,y,final,win=observed
    ll,v,T,c2=net.after(h,a,y,grad=True)
    if env is not None:
        final=np.where(f,t,ll.argmax(1))
        win=(u<np.where(final,np.where(mode,.9,.1),.5)).astype(int)
    net.zero()
    z=ll[idx,final];w=l[idx,a]
    d=np.zeros_like(ll);d[idx,final]=(expit(z)-win)/n
    dh=net.back(net.dvalue(v,T,d),c2)
    e=np.zeros_like(l);e[idx,a]=(expit(w)-win)/n
    if net.split:
        routed=np.zeros_like(h).reshape(n,3,net.d)
        use=a!=3
        routed[use,a[use]]=dh[use]
        routed[~use]=dh[~use,None,:]/3
        dh=routed.reshape(h.shape)
        e=np.stack([e[:,:3],np.repeat(e[:,3:]/3,3,1)],2).reshape(-1,2)
    net.g['R']+=H.T@e;net.g['t']+=e.sum(0)
    df=(e@net.p['R'].T)*(1-H*H)
    net.g['F']+=h.T@df;net.g['f']+=df.sum(0)
    net.back(dh+df@net.p['F'].T,c)
    loss=np.mean(np.logaddexp(0,z)+np.logaddexp(0,w)-win*(z+w))
    return (a,y,final,win),loss

def pack(inputs,observed):
    b,s,A,o=inputs;a,y,t,w=observed
    return (b+(s<<1)+(A@np.array([8,16,32]))+(o<<6)+(a<<8)+(y<<10)+(t<<11)+(w<<12)).astype('uint16')

def unpack(r):
    r=r.astype(int)
    return (r&1,(r>>1)&3,(r[:,None]>>np.array([3,4,5]))&1,(r>>6)&3),((r>>8)&3,(r>>10)&1,(r>>11)&1,(r>>12)&1)

def train(kind,i,folder):
    from transfer import evaluate
    assert kind in ('seq','split') and 0<=i<5
    seed=(2100000 if kind=='seq' else 2200000)+101*i
    data=2300000+101*i
    out=folder/f'x_{kind}_{seed}.zip'
    if out.exists():raise FileExistsError(out)
    active=Agent(seed,kind);passive=Agent(seed+37,kind)
    rng=np.random.default_rng(data)
    episodes=np.empty((STEPS,N),'uint16')
    t=time.monotonic()
    for j in range(STEPS):
        inputs,env=world(rng,N)
        obs,_=batch(active,inputs,env=env)
        episodes[j]=pack(inputs,obs)
        visible,replay=unpack(episodes[j])
        batch(passive,visible,observed=replay)
        active.step();passive.step()
    arrays={'episodes':episodes};scores={}
    for role,net in [('active',active),('observer',passive)]:
        assert all(np.isfinite(v).all() for v in net.p.values())
        scores[role],states=evaluate(net)
        arrays.update({role+'/weights/'+k:v for k,v in net.p.items()})
        arrays.update({role+'/test/'+k:v for k,v in states.items()})
    save(out,dict(task='X',kind=kind,index=i,seed=seed,observer=seed+37,env=data,metrics=scores,
                  seconds=time.monotonic()-t),arrays)
    print(out.name,'complete',flush=True)
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
