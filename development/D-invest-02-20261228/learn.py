from world import IDX,CT,BT,MASS,save,state_features,backward,visit
import numpy as np
import sys,platform
SEEDS=(11,23,37)
def init(seed):
    g=np.random.default_rng(seed)
    par=[]
    for n,m in ((9,24),(24,24),(24,1)):
        k=np.sqrt(6/(n+m))
        par.extend([g.uniform(-k,k,(n,m)),np.zeros(m)])
    return par
def net(x,par):
    a=np.tanh(x@par[0]+par[1])
    b=np.tanh(a@par[2]+par[3])
    p=1/(1+np.exp(-(b@par[4]+par[5])))
    return p[:,0],a,b
def batch(seed,n=1600,m=96):
    g=np.random.default_rng(2026122800+seed)
    return (g.choice(len(IDX),(n,m),p=MASS),
            g.choice([.24,.26,.28,.32],(n,m)),
            g.choice([0.,0.,0.,.01,.03,.05,.07,.09],(n,m)))
def step(par,mode,idx,a,d):
    x=state_features(IDX[idx],a,d).reshape(-1,9)
    s,j=IDX[idx].T
    c,b=CT[s],BT[j]
    y,h,k=net(x,par)
    p=y.reshape(b.shape)
    val,gap=backward(a,d,c,b,p)
    occ=visit(c,b,p)
    if mode=='short':
        gap=a[:,None]-b
        gap[:,0]-=d
    u=(-occ*gap*p*(1-p)/len(idx)).reshape(-1,1)
    v=(u@par[4].T)*(1-k*k)
    w=(v@par[2].T)*(1-h*h)
    grad=[x.T@w,w.sum(0),h.T@v,v.sum(0),k.T@u,u.sum(0)]
    return val[:,0].mean(),grad
def train(seed,mode,draws):
    par=init(seed)
    record={f'initial_{i}':t.copy() for i,t in enumerate(par)}
    m=[np.zeros_like(t) for t in par]
    v=[np.zeros_like(t) for t in par]
    curve=[]
    for it,items in enumerate(zip(*draws),1):
        loss,gr=step(par,mode,*items)
        curve.append([loss,np.sqrt(sum(np.sum(t*t) for t in gr))])
        assert np.isfinite(curve[-1]).all()
        for i,g in enumerate(gr):
            m[i]=.9*m[i]+.1*g
            v[i]=.999*v[i]+.001*g*g
            par[i]-=.005*(m[i]/(1-.9**it))/(np.sqrt(v[i]/(1-.999**it))+1e-8)
        if it%400==0:print(seed,mode,it,*curve[-1],flush=True)
    save('raw/'+mode+str(seed)+'.npz',**record,curve=curve,**{f'final_{i}':t for i,t in enumerate(par)})
if __name__=='__main__':
    print(sys.version,np.__version__,platform.machine(),platform.system(),flush=True)
    for seed in SEEDS:
        draws=batch(seed)
        save(f'raw/draws{seed}.npz',idx=draws[0],a=draws[1],d=draws[2])
        for mode in ('full','short'):train(seed,mode,draws)
