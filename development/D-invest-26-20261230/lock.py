from market import *
from learner import *
NAMES=['Init','Own','Probe','Full','ForceB','Zero','GateB25']
def lock(b):
    z=read(f'bank{b}');p=read(f'plan{b}')
    w,x=nominate(p['f'],p['p'],z['ids63'].reshape(-1,63))
    l,m,v,allbud=map(np.stack,zip(*(assign(s,x[i]) for i,s in enumerate(SEEDS))))
    d=allbud[:,0]
    c=np.broadcast_to(PRICES[None,:,None,:],d.shape)
    pre=np.concatenate([np.broadcast_to(x[:,None],(*l.shape,8)),np.stack([l,d/10,c==4],axis=-1)],axis=-1)
    legacy=np.stack([score(read(f'EB{s}'),pre[i]).mean(-1) for i,s in enumerate(SEEDS)])-COST
    X=context(x)
    scores=[];curves=[]
    for i,s in enumerate(SEEDS):
        scores.append([]);curves.append([])
        for arm in NAMES[:4]:
            model=read(arm+str(s))
            scores[-1].append(score(model,X[i]))
            if arm!='Init':
                curve=[]
                for it in range(8):
                    params=dict(model,**{f'w{k}':model[f'pass{k}'][it] for k in range(6)})
                    curve.append(score(params,X[i]))
                assert np.array_equal(curve[-1],scores[-1][-1])
                curves[-1].append(curve)
    scores=np.array(scores)
    assert np.isfinite(scores).all()
    buy=np.concatenate([scores>0,np.ones_like(scores[:,:1],bool),np.zeros_like(scores[:,:1],bool),legacy[:,None]>0],axis=1)
    save(f'lock{b}',who=w,x=X,budget=d,legacy=legacy,score=scores,buy=buy,curves=curves,names=NAMES)
    print(b,len(np.unique(w)),flush=True)
if __name__=='__main__':
    for b in BLOCK:lock(b)
