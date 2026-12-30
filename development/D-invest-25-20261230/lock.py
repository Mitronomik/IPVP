from learn import *
def lock(b):
    z=read(f'bank{b}');p=read(f'plan{b}')
    who,x=nominate(p['f'],p['p'],z['ids63'].reshape(-1,63))
    l,m,v,budget=map(np.stack,zip(*(assign(s,x[i]) for i,s in enumerate(SEEDS))))
    # Only Net from D24. No decisions can use the fresh potential tapes yet.
    d=budget[:,0]
    c=np.broadcast_to(PRICES[None,:,None,:],d.shape)
    pre=pre_x(x[:,None],l,d/10,c)
    predicted=np.stack([np.stack([score(read(f'E{kind}{s}'),pre[i]) for kind in 'AB'])
                        for i,s in enumerate(SEEDS)])
    entry=predicted.mean(-1)>COST
    assert np.isfinite(predicted).all() and (d.sum(-1)==40).all()
    save(f'lock{b}',who=who,x=x,loss=l,value=v[:,0],budget=d,pre=pre,
        predicted=predicted,entry=entry,prices=PRICES)
    print(b,len(np.unique(who)),flush=True)
if __name__=='__main__':
    for b in BLOCK:lock(b)
