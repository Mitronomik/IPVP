"""One opportunity per presented context. Only an observed net payment reaches the learner."""
from allocate import *
def prior(tag,*keys):
    with np.load(prior_dir(25)/f'{tag}.npz') as u:return [u[k] for k in keys]
def context(x):
    # x [seed,row,slot,8]. Remove A and rank. Slot order is contract order in mixed worlds.
    out=[]
    for price in PRICES:
        order=np.argsort(price,kind='stable')
        z=np.concatenate([x[...,2:],np.broadcast_to((price==4)[:,None],(*x.shape[:-1],1))],axis=-1)
        out.append(z[:,:,order].reshape(*x.shape[:2],14))
    return np.stack(out,axis=1)
def bscore(s,a,qty,c):
    return score(read(f'B{s}'),np.stack(np.broadcast_arrays(a,qty/10,c==4),axis=-1))
def draw(b,r,g):
    # g [5,48,2,2,100]. Distinct random worlds per row and slot.
    g=g.reshape(5,-1,2,100).transpose(1,0,2,3)
    ar,obs=sample(b,200+r,30,g)
    ix=np.column_stack([np.arange(24).reshape(6,4),24+np.arange(6)]).ravel()
    obs=np.take(obs,ix,axis=3)
    hashes=np.array([hashlib.sha256(x.tobytes()).hexdigest() for x in [ar['tau'],ar['k'],ar['bits'],obs]])
    f=np.stack([features(obs[:,:,:,:n]) for n in (10,20,30)])
    a=np.stack([score(read(f'A{s}'),f[:,:,i,:]).reshape(3,-1,2) for i,s in enumerate(SEEDS)])
    return a,hashes
def build(b):
    w,x,d=prior(f'lock{b}','who','x','budget')
    j=prior(f'out{b}','j')[0]
    gaps=prior(f'bank{b}','gaps')[0][:,0][w]
    a,h=map(np.stack,zip(*(draw(b,r,gaps) for r in range(8))))
    a=a.transpose(1,0,2,3,4)
    d=d[:,:2]
    prices=PRICES[None,:2,None,:]
    purchased=np.stack([np.take_along_axis(a[i],np.broadcast_to(d[i]//10-1,(8,*d.shape[1:])),axis=1)
                        for i in range(len(SEEDS))])
    v=np.stack([bscore(s,purchased[i],d[i],prices) for i,s in enumerate(SEEDS)])
    payout=np.where(j[:,None,None]<0,j[:,None,None]*prices,j[:,None,None])
    y=((v>0)*payout).mean(-1)-COST
    assert y.shape==(5,8,2,48)
    save(f'trainingMarket{b}',w=w,x=context(x)[:,:2],a=a,h=h,v=v,y=y)
    print(b,y.shape,flush=True)
if __name__=='__main__':
    for b in range(1001,1013):build(b)
