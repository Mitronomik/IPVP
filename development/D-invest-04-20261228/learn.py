"""A shared learned weighting rule. One observation group per action.
No access to the oracle, environment identity, true effect or sample design."""
import numpy as np,sys,platform
from data import validate,stream,seeds,draw,moments,save
def init(seed):
    rng=stream(seed,0)
    g=np.sqrt(6/21)
    return [rng.uniform(-g,g,(5,16)),np.zeros(16),np.zeros((16,1)),np.zeros(1)]
def prepare(m):
    n=m[...,0]
    means=m[...,1]/n
    p=n[:,1,:]/n.sum(1)
    r=n.sum(1)/n.sum((1,2))[:,None]
    diff=means[:,1]-means[:,0]
    x=np.stack((2*p-1,2*p[:,::-1]-1,2*r-1,diff/.3,diff[:,::-1]/.3),axis=-1)
    return x.reshape(-1,5),np.log(p/(1-p)),means[:,0],diff
def forward(work,weights):
    x,base,first,diff=work
    a,b,c,d=weights
    h=np.tanh(x@a+b)
    y=(h@c+d).reshape(-1,2)+base
    w=1/(1+np.exp(-y))
    return first+w*diff,w,h
def target(m):
    counts,sums,squares=m.sum(1).transpose(2,0,1)
    N=counts.sum()
    return counts/N,sums/N,squares.sum()/N
def derivative(work,weights,sub):
    v,w,h=forward(work,weights)
    n,y,u=sub
    loss=u+(n*v*v-2*y*v).sum()
    delta=(2*(n*v-y)*work[3]*w*(1-w)).reshape(-1,1)
    grad_h=(delta@weights[2].T)*(1-h*h)
    return loss,[work[0].T@grad_h,grad_h.sum(0),h.T@delta,delta.sum(0)]
def train(seed,work,sub):
    weights=init(seed)
    mem=[np.zeros_like(p) for p in weights]
    var=[np.zeros_like(p) for p in weights]
    log=[];archive=[]
    for i in range(1201):
        loss,g=derivative(work,weights,sub)
        log.append([loss,np.sqrt(sum(np.sum(t*t) for t in g))])
        archive.append(np.concatenate([w.ravel() for w in weights]))
        if i==1200:break
        for j,t in enumerate(g):
            mem[j]=.9*mem[j]+.1*t
            var[j]=.999*var[j]+.001*t*t
            weights[j]-=.005*(mem[j]/(1-.9**(i+1)))/(np.sqrt(var[j]/(1-.999**(i+1)))+1e-8)
    assert np.isfinite(log).all()
    return weights,log,archive
if __name__=='__main__':
    validate()
    print(sys.version,np.__version__,platform.machine(),platform.system(),flush=True)
    for seed in seeds:
        z=draw(seed,True)
        m=moments(z)
        save('training'+str(seed),**z,moments=m)
        work=prepare(m[:,0])
        for j,name in enumerate(('varied','same'),1):
            weights,curve,history=train(seed,work,target(m[:,j]))
            save(name+str(seed),curve=curve,history=history,**{'param'+str(i):u for i,u in enumerate(weights)})
            print(seed,name,curve[0],curve[-1],flush=True)
