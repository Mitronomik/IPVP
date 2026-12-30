"""One causal prefix per candidate. Precomputed prefix table is indexed only by paid counts."""
from screen import *
POL=('N','Return','One','Equal','Fixed4','Greedy','Replay','Zero','Now')
PRUNE=('N','Greedy')
def choose(scores,eligible):
    return np.where(eligible,scores,-np.inf).argmax(1)
def fallback(v,visits,live):
    a=np.where((visits>0)&live,np.maximum(0,v),0.)
    best=a.argmax(1);m=np.broadcast_to(a.max(1,keepdims=True),a.shape).copy()
    a[np.arange(len(v)),best]=0
    m[np.arange(len(v)),best]=a.max(1)
    return m
def route(ids,V,F,g,mode,replay=None):
    n,k=ids.shape
    rows=np.arange(n)
    live=np.ones_like(ids,bool);paid=np.zeros_like(ids,'i1')
    order=np.argsort(-V[0,ids],axis=1,kind='stable')
    rank=order.argsort(1)
    pick=np.full((n,8),-1,'i2');received=np.full((n,8),np.nan)
    masks=[];gs=[]
    for step in range(8):
        if mode in ('Now','Zero'):break
        v=V[paid,ids]
        masks.append(live.copy())
        if mode in ('N','Return'):
            m=fallback(v,paid,live)
            current=F[paid,ids]
            priority=score(g,gate(v,m,current))
            gs.append(priority)
            candidate=choose(priority,live)
        elif mode=='Greedy':candidate=choose(v,live)
        elif mode=='One':candidate=order[:,0]
        elif mode=='Fixed4':candidate=order[:,step//2]
        elif mode=='Equal':candidate=order[:,step%k]
        elif mode=='Replay':
            target=replay[:,step]
            candidate=np.where(target>=0,order[rows,target],-1)
        else:raise ValueError(mode)
        do=live.any(1)&(candidate>=0)
        t=rows[do];i=candidate[t]
        assert live[t,i].all()
        paid[t,i]+=1
        pick[t,step]=i
        received[t,step]=V[paid[t,i],ids[t,i]]
        if mode in PRUNE:live[t,i]=received[t,step]>0
    values=V[paid,ids]
    valid=live&((paid>0)|(mode=='Now'))&(values>0)
    final=np.where(valid.any(1),choose(values,valid),-1)
    assert np.array_equal(paid.sum(1),(pick>=0).sum(1)) and (paid.sum(1)<=8).all()
    result=dict(pick=pick,paid=paid,final=final)
    if mode not in ('Zero','Now'):
        result.update(received=received,mask=np.packbits(np.stack(masks+[live],axis=1),axis=2))
    if gs:result['priority']=np.stack(gs,axis=1)
    if mode=='N':
        result['ranks']=np.where(pick>=0,rank[rows[:,None],pick],-1)
    return result
