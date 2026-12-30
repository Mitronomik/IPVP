"""Finite horizon stopping on observable prefixes. One regressor per early decision."""
from allocate import *
T=(0,2,4,6,8)
def frame(ids,V,F,path,t):
    n=len(ids);ix=np.arange(n)
    paid=np.zeros_like(ids,'i1')
    for d in range(t):
        j=path['pick'][:,d]
        assert (j>=0).all()
        paid[ix,j]+=1
    v=V[paid,ids]
    valid=(v>0)&((paid>0)|(t==0))
    leader=choose(v,valid)
    winner=np.where(valid.any(1),leader,-1)
    if t==8:assert np.array_equal(winner,path['final'])
    count=paid[ix,leader]
    idx=ids[ix,leader]
    a=np.where(valid,v,0)
    top=a.max(1);a[ix,leader]=0
    start=V[0,ids]
    x=np.column_stack([top,top-a.max(1),valid.sum(1),(paid>0).sum(1),
        count,V[0,idx],start.mean(1),start.std(1),np.where(paid==0,start,-np.inf).max(1),
        F[count,idx,33:]])
    assert np.isfinite(x).all()
    return winner,x
def frames(ids,V,F,path):
    return [np.stack(s,axis=1) for s in zip(*(frame(ids,V,F,path,t) for t in T))]
def schedule(s,leaders,X):
    a=np.column_stack([score(read(f'R{s}_{t}'),X[:,i]) for i,t in enumerate(T[:-1])])
    ok=(leaders[:,:4]>=0)&(a>0)
    return a,np.column_stack([ok,np.ones(len(X),bool)]).argmax(1)
def batches(a):
    n=a.shape[3]//5
    i=np.column_stack([np.arange(4*n).reshape(n,4),np.arange(4*n,5*n)]).ravel()
    return a[:,:,:,i]
def training(b):
    with np.load(prior_dir(21)/f'bank{b}.npz') as u:
        a=u['obs'][:,None];ids=u['ids10_63'].reshape(-1,63)
    with np.load(prior_dir(21)/f'duel{b}.npz') as u:duel=batches(u['obs'][:,None])
    tape=batches(a[:,:,:,10:])
    y=money(tape[:,:,:,40:])[:,0]
    search=np.concatenate([a[:,:,:,:10],duel],axis=3)
    F=np.stack([inputs(search[:,:,:,:10+5*t])[:,0] for t in range(9)])
    conf=np.stack([features(tape[:,:,:,:40-5*t])[:,0] for t in T[:-1]])
    for s in SEEDS:
        net=read(f'A{s}');V=score(net,F[...,:33])
        path=route(ids,V,F,read(f'G{s}'),'N')
        cand,X=frames(ids,V,F,path)
        j=ids[np.arange(len(ids))[:,None],cand]
        verify=score(net,conf)[np.arange(4),j[:,:4]]
        accepted=(cand>=0)&np.column_stack([verify>0,np.ones(len(j),bool)])
        yield s,dict(block=np.full(len(j),b),X=X,candidate=cand,verify=verify,
                     pick=path['pick'],payout=np.where(cand>=0,y[j],0.),stop=np.where(accepted,y[j],0.))
def train():
    data={s:[] for s in SEEDS}
    for b in range(601,613):
        for s,z in training(b):data[s].append(z)
    for s,parts in data.items():
        z={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
        cont=z['stop'][:,4];n=len(cont)
        for i in reversed(range(4)):
            t=T[i];X=z['X'][:,i];ok=z['candidate'][:,i]>=0
            delta=z['stop'][:,i]-cont
            model=fit(X[ok],delta[ok],s,100+t,(16,8),16)
            save(f'R{s}_{t}',**model)
            pred=score(model,X)
            z[f'delta{t}']=delta;z[f'pred{t}']=pred
            cont=np.where(ok&(pred>0),z['stop'][:,i],cont)
            print(s,t,n,ok.sum(),model['steps'],model['loss'][-1],flush=True)
        _,j=schedule(s,z['candidate'],z['X'])
        assert np.array_equal(z['stop'][np.arange(n),j],cont)
        save(f'train{s}',**z,decision=j)
if __name__=='__main__':train()
