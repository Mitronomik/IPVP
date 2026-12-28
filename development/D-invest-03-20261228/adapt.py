"""One learned logit offset, two distinct credit schemes, two restricted controls."""
import numpy as np
from simulator import validate,prepare,sample,save,seeds,train,test,T,K,N
import sys,platform
names=['direct','critic','early','shuffled']
Y=np.arange(9)[None,None,:]-.27*np.arange(1,9)[None,:,None]
initial=np.arange(2)[:,None,None]-.27
def update(hist,method,mem,p,permutation):
    # Learner input contains only its own observed outcomes.
    byact=hist.sum(axis=0,dtype=np.int64)
    totals=byact.sum((1,2,3))
    if method=='shuffled':
        idx=np.repeat(np.arange(144),byact.sum(0).ravel())
        a,b=np.split(permutation(idx),[totals[0]])
        seen=np.array([np.bincount(u,minlength=144) for u in (a,b)]).reshape(2,2,8,9)
    else:seen=byact
    scores=initial if method=='early' else Y
    mem[:,0]+=totals
    mem[:,1]+=(seen*scores).sum((1,2,3))
    vari=p*(1-p)
    scale=max(.005,vari.mean())
    if method=='direct':
        residual=np.array([-p,1-p]).T
        cost=(hist*Y).sum((2,3,4))
        cost[:,1]+=train*hist[:,1].sum((1,2,3))
        grad=(cost*residual).sum()/(N*K*scale)
    elif mem[:,0].min()==0:grad=0.
    else:
        a,b=mem[:,1]/mem[:,0]
        grad=np.mean(vari*(train-(a-b)))/scale
    return grad,seen
def stream(seed,w,rep,m,base,draw):
    g=np.random.default_rng([2026122803,seed,w,rep,m])
    state=np.zeros((T+1,2,2))
    z=np.zeros(T+1)
    h=[];observed=[];gradients=[]
    for k in range(T):
        p=1/(1+np.exp(-base-z[k]))
        h.append(draw(g,p))
        state[k+1]=state[k]
        grad,seen=update(h[-1],names[m],state[k+1],p,g.permutation)
        gradients.append(grad)
        observed.append(seen)
        z[k+1]=np.clip(z[k]-400/(k+2)*grad,-45,45)
    return np.array(h),np.array(observed,dtype=np.uint32),z,state,np.array(gradients)
if __name__=='__main__':
    validate()
    print(sys.version,np.__version__,platform.machine(),platform.system(),flush=True)
    for seed in seeds:
        base,y,dist=prepare(seed)
        save(f'raw/env{seed}.npz',base=base,y=y,law=dist,train=train,test=test)
        for w in range(3):
            ms=range(4 if w==0 else 2)
            records=[stream(seed,w,rep,m,base,lambda g,p:sample(g,p,dist[w])) for m in ms for rep in range(5)]
            h,o,z,state,grad=[np.stack(data) for data in zip(*records)]
            assert (h.sum(axis=(3,4,5,6))==N).all()
            assert np.isfinite(z).all() and (abs(z)<=45).all()
            save(f'raw/trace{seed}_{w}.npz',counts=h,observed=o,z=z,memory=state,gradient=grad)
            print(seed,w,len(records),h.sum(),'episodes',flush=True)
