"""Neural synthesis from x and signed outcomes alone. No world or mode imports."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'B-20261228-21/src'))
from neural import Adam

R, STEPS = 24, 96
# Rows correspond to (--), (-+), (+-), (++). Generic bilinear interpolation.
H = np.array([[1,-1,-1,1],[1,-1,1,-1],[1,1,-1,-1],[1,1,1,1]])/4

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-14)

def init(rng):
    return dict(sel=rng.normal(0,1,(R,6,6)), table=rng.normal(0,.8,(R,5,4)))

def loss_grad(x,target,net,temp):
    """Minimise summed MSE over all readout depths and independent starts."""
    z=net['sel']/temp
    p=np.exp(z-z.max(-1,keepdims=True))
    p/=p.sum(-1,keepdims=True)
    t=(p.reshape(-1,6)@x.T).reshape(len(p),6,-1)
    g=np.tanh(net['table'])
    a,b,c,d=(g@H).transpose(2,1,0)[:,:,:,None]
    s=[t[:,0]]
    loss=0.
    for i in range(5):
        h,q=s[-1],t[:,i+1]
        s.append(a[i]+b[i]*h+c[i]*q+d[i]*h*q)
        loss+=.5*((s[-1]-target)**2).sum()/len(x)
    dt=np.empty_like(t)
    dc=np.empty_like(g)
    ds=0.
    for i in reversed(range(5)):
        h,q=s[i],t[:,i+1]
        ds=ds+(s[i+1]-target)/len(x)
        dc[:,i]=np.stack([ds.sum(1),(ds*h).sum(1),(ds*q).sum(1),(ds*h*q).sum(1)],axis=1)
        dt[:,i+1]=ds*(c[i]+d[i]*h)
        ds=ds*(b[i]+d[i]*q)
    dt[:,0]=ds
    dp=(dt.reshape(-1,len(x))@x).reshape(p.shape)
    return loss,dict(sel=p*(dp-(dp*p).sum(-1,keepdims=True))/temp,
                     table=(dc@H.T)*(1-g*g))

def fit(x,y,start):
    axis=np.linalg.svd(y,full_matrices=False)[2][0]
    target=y@axis
    target=np.clip(target/max(np.sqrt(np.mean(target**2)),1.e-12),-1,1)
    net={k:v.copy() for k,v in start.items()}
    opt=Adam()
    curve=[]
    for step in range(STEPS):
        loss,grad=loss_grad(x,target,net,1.-.78*step/(STEPS-1))
        opt.step(net,grad,.085)
        curve.append(loss/(5*R))
    return net,curve

def hard(net):
    return net['sel'].argmax(-1),np.where(net['table']>=0,1,-1)

def prefixes(x,idx,gate):
    inputs=x.T[idx].astype(np.int8)
    row=np.arange(len(idx))[:,None]
    h=inputs[:,0]
    out=[]
    for i in range(5):
        h=gate[row,i,2*(h>0)+(inputs[:,i+1]>0)]
        out.append(h)
    return np.stack(out,axis=1)

def select(x,y,idx,gate):
    out=prefixes(x,idx,gate)
    cov=(out.reshape(-1,len(x))@y).reshape(-1,5,7)
    score=np.linalg.norm(cov,axis=-1)
    # Break ties in favour of shorter programs.
    depth,r=np.unravel_index(score.T.argmax(),score.T.shape)
    return np.r_[depth+2,idx[r],gate[r].ravel()].astype('int8'),unit(cov[r,depth])

def execute(x,code):
    return prefixes(x,code[:,1:7],code[:,7:].reshape(-1,5,4))[np.arange(len(code)),code[:,0]-2]

def build(x,y,rng):
    start=init(rng)
    perm=rng.permutation(len(x))
    train,curve=fit(x,y,start)
    sham,sham_curve=fit(x,y[perm],start)
    random=(rng.integers(6,size=(R*STEPS,6)),2*rng.integers(2,size=(R*STEPS,5,4),dtype='int8')-1)
    codes,actions=zip(select(x,y,*hard(train)),select(x,y,*hard(start)),
                      select(x,y[perm],*hard(sham)),select(x,y,*random))
    return dict(code=np.stack(codes),action=np.stack(actions),perm=perm,
                curve=np.array([curve,sham_curve]),**{k:np.stack([train[k],sham[k]]) for k in train})
