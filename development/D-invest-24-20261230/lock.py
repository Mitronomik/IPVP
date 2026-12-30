"""Allocate the whole portfolio before independent confirmation."""
from risk import *
def split(q):
    z=20+10*np.sign(q[...,0]-q[...,1]).astype('i1')
    return np.stack([z,40-z],axis=-1)
def assign(s,raw):
    x=np.broadcast_to(raw,(4,*raw.shape))
    c=np.broadcast_to(PRICES[:,None,:],x.shape[:-1])
    loss=predict(s,x,c)
    mu=read(f'L{s}')['base'][(c==4).astype(int)]
    budgets={};vout=[]
    for mode,l in zip(MODES[:4],[loss,predict(s,x,c[...,::-1]),predict(s,x,c*0+1),mu]):
        v10,v30=[score(read(f'V{r}_{s}'),cat(x,l)) for r in (10,30)]
        sums=np.stack([np.zeros_like(c[...,0]),v10[...,0]+v30[...,1],v30[...,0]+v10[...,1]],-1)
        budgets[mode]=np.array([[20,20],[10,30],[30,10]],'i1')[sums.argmax(-1)]
        vout.append(np.stack([v10,v30]))
    for m,pair in zip(['Equal','First','Second','Zero'],[[20,20],[30,10],[10,30],[0,0]]):
        budgets[m]=np.broadcast_to(pair,c.shape)
    budgets['Risk']=split(loss);budgets['Price']=split(c)
    v=np.stack([budgets[k] for k in MODES]).astype('i1')
    assert (v[:-1].sum(-1)==40).all() and (v[-1]==0).all()
    assert (v[2]==v[2,0]).all() and (v[1,0]==v[0,1]).all() and (v[1,1]==v[0,0]).all()
    return loss,mu,np.stack(vout),v
def lock(b):
    z=read(f'bank{b}');p=read(f'plan{b}')
    who,x=nominate(p['f'],p['p'],z['ids63'].reshape(-1,63))
    l,m,v,budget=map(np.stack,zip(*(assign(s,x[i]) for i,s in enumerate(SEEDS))))
    assert np.isfinite(v).all() and np.isfinite(l).all()
    save(f'lock{b}',who=who,x=x,loss=l,mean=m,value=v,budget=budget,prices=PRICES,modes=MODES)
    print(b,len(np.unique(who)),flush=True)
if __name__=='__main__':
    for b in BLOCK:lock(b)
