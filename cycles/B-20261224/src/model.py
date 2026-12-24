"""Small NumPy GRU. Reverse mode differentiation of the actual unrolled network."""
import numpy as np
from scipy.special import expit
SEEDS=[10241,20483,30707,40813,50923]
STEPS=2400
BATCH=256

def bits(indices,n):
    return ((indices[...,None]>>np.arange(n-1,-1,-1))&1).astype('int8')

def binary(x):
    return x.astype('float32')*2-1

class Net:
    def __init__(self,seed,width=12,dtype='float32'):
        self.d=width; self.dtype=dtype
        rng=np.random.default_rng(seed)
        def w(a,b):
            return rng.normal(0,(2/(a+b))**.5,(a,b)).astype(dtype)
        def z(n): return np.zeros(n,dtype=dtype)
        d=width
        self.p=dict(W=w(d+2,2*d),b=z(2*d),U=w(d+2,d),u=z(d),
                    F=w(d,d),f=z(d),V=w(d,2),v=z(2),R=w(d,1),t=z(1))
        self.p['b'][:d]=1.
        self.m={k:np.zeros_like(v) for k,v in self.p.items()}
        self.s={k:np.zeros_like(v) for k,v in self.p.items()}
        self.i=0
    def save(self,path):
        np.savez(path,**self.p)
    def zero(self):
        self.g={k:np.zeros_like(v) for k,v in self.p.items()}
    def gru(self,x,h=None,grad=False):
        P=self.p; d=self.d
        if h is None:h=np.zeros((x.shape[1],d),self.dtype)
        cache=[]
        for a in x:
            X=np.concatenate((a,h),1)
            gates=expit(X@P['W']+P['b'])
            z,r=gates[:,:d],gates[:,d:]
            Y=np.concatenate((a,h*r),1)
            g=np.tanh(Y@P['U']+P['u'])
            if grad:cache.append((X,Y,z,r,g))
            h=g+z*(h-g)
        return h,cache
    def back(self,delta,cache):
        P=self.p; G=self.g
        for X,Y,z,r,g in reversed(cache):
            h=X[:,2:]
            du=delta*(1-z)*(1-g*g)
            G['U']+=Y.T@du; G['u']+=du.sum(0)
            dy=du@P['U'][2:].T
            dz=delta*(h-g)*z*(1-z)
            dr=dy*h*r*(1-r)
            dw=np.concatenate((dz,dr),1)
            G['W']+=X.T@dw; G['b']+=dw.sum(0)
            delta=delta*z+dy*r+dw@P['W'][2:].T
        return delta
    def value(self,h):
        a=np.tanh(h@self.p['F']+self.p['f'])
        return a@self.p['V']+self.p['v'],a
    def dvalue(self,h,a,d):
        self.g['V']+=a.T@d; self.g['v']+=d.sum(0)
        da=(d@self.p['V'].T)*(1-a*a)
        self.g['F']+=h.T@da; self.g['f']+=da.sum(0)
        return da@self.p['F'].T
    def read(self,h):
        return expit((h@self.p['R']+self.p['t'])[:,0])
    def step(self):
        self.i+=1
        lr=.005*(1-.999**self.i)**.5/(1-.9**self.i)
        for k,v in self.p.items():
            g=self.g[k]
            m=self.m[k]; s=self.s[k]
            m*=.9; m+=.1*g
            s*=.999;s+=.001*g*g
            v-=lr*m/(np.sqrt(s)+1e-8)

def open_input(which,seen):
    v=np.zeros((2,len(which),2),'float32')
    v[0,:,1]=binary(seen)*which
    return v

def pick(rng,logits):
    return np.where(rng.random(len(logits))<.5,rng.integers(2,size=len(logits)),logits[:,1]>logits[:,0]).astype('int8')

def world0(rng,n):
    truth=rng.integers(0,2,n*2,dtype='int8')
    y=np.empty((12,n*2),dtype='int8')
    for t in range(12):
        if t:truth^=rng.random(n*2)<1/16
        y[t]=truth^(rng.random(n*2)<3/8)
    return y,truth

def b0(net,rng=None,n=BATCH,rec=None):
    if rec is None:
        y,truth=world0(rng,n)
    else:
        n=len(rec);y=np.concatenate([bits(rec>>12,12),bits(rec,12)],0).T
    x=np.zeros((12,2*n,2),'float32');x[:,:,0]=binary(y)
    h,c=net.gru(x,grad=True); V,H=net.value(h)
    L=V[:n]+V[n:,::-1]
    row=np.arange(n)
    if rec is None:
        action=pick(rng,L)
        seen=truth[row+n*action.astype(int)]
        query=rng.integers(2,size=n,dtype='int8')
    else:
        action=((rec>>24)&1).astype('int8');seen=(rec>>25)&1;query=((rec>>26)&1).astype('int8')
    ix=row+query.astype(int)*n
    after,c2=net.gru(open_input(query==action,seen),h[ix],True)
    p=net.read(after)
    if rec is None:
        ans=(p>.5).astype('int8')
        score=(ans==truth[ix]).astype('int8')
        target=ans^(1-score)
        coded=(y.T.astype('uint32')@(1<<np.arange(11,-1,-1,dtype='uint32')))
        rec=(coded[:n]<<12)|coded[n:]
        for j,t in enumerate((action,seen,query,ans,score)):
            rec|=t.astype('uint32')<<(24+j)
    else:
        ans=(rec>>27)&1; score=(rec>>28)&1;target=ans^(1-score)
    net.zero()
    dq=np.zeros_like(L);dq[row,action]=(expit(L[row,action])-score.astype(net.dtype))/n
    dh=net.dvalue(h,H,np.concatenate([dq,dq[:,::-1]],0))
    dr=(p-target.astype(net.dtype))[:,None]/n
    net.g['R']+=after.T@dr;net.g['t']+=dr.sum(0)
    dh[ix]+=net.back(dr@net.p['R'].T,c2)
    net.back(dh,c)
    return rec

def b5(net,rng=None,n=BATCH,rec=None,blind=False):
    if rec is None:
        mode=rng.integers(2,size=n,dtype='int8')
        a=rng.integers(2,size=(8,n),dtype='int8')
        noise=rng.random((8,n))
        y=np.where(mode[None,:]==1,a^(noise<.2),noise<.5).astype('int8')
    else:
        n=len(rec);a=bits(rec>>8,8).T;y=bits(rec,8).T
    x=np.stack((binary(a),binary(y)),axis=2)
    if blind:x[:,:,0]=0
    h,c=net.gru(x,grad=True);L,H=net.value(h)
    if rec is None:
        goal=rng.integers(2,size=n,dtype='int8')
        action=pick(rng,L) # 1 = regular channel
        outcome=np.where(action==1,np.where(mode==1,goal^(rng.random(n)<.2),rng.integers(2,size=n)),goal^(rng.random(n)<.35))
        score=(goal==outcome).astype('int8')
        base=1<<np.arange(7,-1,-1,dtype='uint32')
        rec=((a.T.astype('uint32')@base)<<8)|(y.T.astype('uint32')@base)
        for j,t in enumerate((action,goal,score)):
            rec|=t.astype('uint32')<<(16+j)
    else:
        action=((rec>>16)&1).astype('int8');score=(rec>>18)&1
    row=np.arange(n);dq=np.zeros_like(L);dq[row,action]=(expit(L[row,action])-score.astype(net.dtype))/n
    net.zero();net.back(net.dvalue(h,H,dq),c)
    return rec
