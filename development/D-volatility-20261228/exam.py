"""Frozen examination and counterfactual query timing."""
from core import *
def params(s,old=False):
    key=Path('reference')/f'weights_{s}_0.npz' if old else ROOT/f'weights_{s}.npz'
    with np.load(key) as f:return [f[f'final{i}'] for i in range(6)],[f[f'q{i}'][-1] for i in range(4)]
def panels():
    g=np.random.default_rng(282703)
    for k in ('paired','ramp'):
        if k=='paired':
            rate=np.repeat(np.array([[0,.09],[.09,0],[0,.09]]),128,axis=0)
        else:
            rate=np.concatenate([np.zeros(96),np.full(96,.02),np.linspace(.02,.14,96),np.full(96,.5),np.zeros(96)])[:,None]
        T,K=rate.shape
        leader0=g.random(N)<.5
        a=np.repeat(leader0,K)
        draws=g.random((4,T,N))
        for j,u in enumerate(draws):save(f'{k}_random{j}',u=u)
        flip=np.repeat(draws[0],K,1)<np.tile(rate,(1,N))
        leader=a^(flip.cumsum(0)%2==1)
        p=np.where(leader,6/7,1/7)
        audit=np.repeat(draws[1],K,1)<p
        target=np.repeat(draws[2],K,1)<p
        common=np.repeat(draws[3],K,1)<.25
        save(k,rate=rate,a=a,leader=leader,audit=audit,target=target,common=common)
def simulate(w,q,a,answer,forced=None):
    h=start(a,w)
    paid=[];ps=[];vs=[]
    for t,ans in enumerate(answer):
        v=values(h,q)
        buy=v[:,1]<v[:,0] if forced is None else forced[t]
        h=step(h,buy*(2.*ans-1),w)
        paid.append(buy);ps.append(head(h,w));vs.append(v)
    return np.array(paid),np.array(ps),np.array(vs)
def timer(b,g):
    t,n=b.shape
    m=int(b.sum())
    phase=g.permutation(n)[None,:]
    j=np.arange(t+1,dtype=np.int64)[:,None]
    p=np.diff((j*m+phase*t)//(t*n),axis=0)>0
    assert p.sum()==m
    return p
def order(s,w,q):
    a=np.array([True,True,False,False])
    signs=np.column_stack(([True]*12+[False]*12,[True,False]*12))
    warm=np.vstack((signs,np.ones((20,2),bool)))
    audit=np.tile(warm,(1,2)) ^ (~a)
    plan=np.ones_like(audit)
    h=start(a,w)
    paid=[];ps=[];qs=[]
    for t,ans in enumerate(audit):
        v=values(h,q)
        buy=plan[t] if t<32 else v[:,1]<v[:,0]
        h=step(h,buy*(2.*ans-1),w)
        paid.append(buy);ps.append(head(h,w));qs.append(v)
    save(f'order_{s}',a=a,answer=audit,buy=paid,pred=ps,q=qs)
def run():
    panels()
    g=np.random.default_rng(282704)
    for s in SEEDS:
        w,q=params(s)
        order(s,w,q)
        for k in ('paired','ramp'):
            d=load(k)
            args=(d['a'],d['audit'])
            b,p,v=simulate(w,q,*args)
            oldb,oldp,_=simulate(*params(s,True),*args)
            masks=dict(native=b,old=oldb,period=timer(b,g))
            if k=='paired':masks.update(yoked=np.roll(b,1,1),replay=oldb,common=d['common'])
            stem=f'{k}_{s}'
            save(stem+'_buy',**masks)
            for i,label in enumerate(('skip','pay')):save(stem+'_'+label,x=v[:,:,i])
            for name,plan in masks.items():
                scores=p if name=='native' else oldp if name=='old' else simulate(w,q,*args,plan)[1]
                for i,label in enumerate(('y','g')[:scores.shape[2]]):save(stem+'_'+name+'_'+label,x=scores[:,:,i])
            print(stem,'saved',flush=True)
if __name__=='__main__':run()
