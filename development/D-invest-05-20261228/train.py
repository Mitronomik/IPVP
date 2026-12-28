from sim import *
from net import init,grad,step,policy
import sys,platform
SIG=np.array([.025,.055,.12,.32,.55])
COST=np.array([.00025,.00075,.002,.008,.012])
T,B=2400,256
def table(delta,w):
    out=[]
    for group in np.array_split(delta,45):
        x=end_input(group[:,None,None,None],np.arange(4)[None,:,None,None],
                     SIG[None,None,:,None],SYMBOLS[None,None,None,:])
        out.append(policy(x.reshape(-1,5),w).astype('uint8').reshape(x.shape[:-1]))
    return np.concatenate(out)
def data(seed,first,n):
    g=rng(seed,2+int(first))
    i=g.integers(0,n,(T,B),dtype=np.int16)
    j=g.integers(0,5,(T,B,2),dtype=np.uint8)
    c=g.integers(0,5,(T,B),dtype=np.uint8)
    a=g.integers(0,4,(T,B),dtype=np.uint8)
    e=g.standard_normal((T,B))
    return i,j,c,a,e
def batch(t,i,j,c,a,e,tab=None):
    # i selects independent histories. Mirrored twins use common random numbers.
    loss=t['loss'][i]
    d=t['delta'][i]
    if tab is None:
        s=SIG[j[np.arange(len(i)),R[a]]]
        obs=quantize(t['mu'][i,:,a]+(s*e)[:,None])
        x=end_input(d[:,None],a[:,None],s[:,None],SYMBOLS[obs])
        return x.reshape(-1,5),loss.reshape(-1,3)
    # Share noise also across potential queries, marginal policy costs unaffected.
    k=j[:,R]
    obs=quantize(t['mu'][i]+(SIG[k]*e[:,None])[:,None,:])
    dec=tab[i[:,None,None],np.arange(4)[None,None,:],k[:,None,:],obs]
    post=np.take_along_axis(loss,dec,axis=2)
    costs=np.c_[loss.mean(1),post.mean(1)+COST[c,None]]
    return start_input(d,SIG[j],COST[c]),costs
def learn(t,seed,tab=None):
    first=tab is not None
    w=init(seed,first)
    m=[np.zeros_like(p) for p in w];v=[p.copy() for p in m]
    base=('start' if first else 'end')+str(seed)
    i,j,c,a,e=data(seed,first,len(t['delta']))
    save(base+'_sample',idx=i,sig=j,cost=c,query=a)
    for k,eps in enumerate(np.array_split(e,4)):save(base+'_eps'+str(k),eps=eps)
    curve=[]
    initw=[u.copy() for u in w]
    for k,items in enumerate(zip(i,j,c,a,e),1):
        x,loss=batch(t,*items,tab)
        risk,g=grad(x,w,loss/.01)
        curve.append([risk*.01,np.sqrt(sum((p*p).sum() for p in g))])
        step(w,m,v,g,k)
    assert np.isfinite(curve).all() and all(np.isfinite(u).all() for u in w)
    save(base,curve=curve,**{f'initial{k}':u for k,u in enumerate(initw)},
         **{f'final{k}':u for k,u in enumerate(w)})
    print(base,'steps',T,'first/last 100 soft risk',np.mean(curve[:100],0)[0],np.mean(curve[-100:],0)[0],flush=True)
    return w
if __name__=='__main__':
    validate()
    print(sys.version,np.__version__,platform.machine(),platform.system(),flush=True)
    for seed in SEEDS:
        t=twin(seed,True)
        save('training'+str(seed),**t)
        w=learn(t,seed)
        tab=table(t['delta'],w)
        save('table'+str(seed),policy=tab)
        learn(t,seed,tab)
