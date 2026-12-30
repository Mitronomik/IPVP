"""Crossed P (planned reachability) and A (real access), also do(c)."""
from learn import *
WEIGHT=np.array([[.4,.1],[.1,.4]])[:,:,None]
def score(u,old,dec,entry):
    s,bit,_=execute(u);q=u['q'];n=len(q)
    c=old[...,0]
    # rows natural P=0/1, do(.05), do(.95), do(.5)
    v=np.vstack([c,np.broadcast_to(np.array([.05,.95,.5])[:,None],(3,n))])
    first=predict(entry,input3(v[None],q,np.array(FEES)[:,None,None]))
    last=predict(dec,input3(v[:,None],q,s))
    renamed=predict(dec,input3(v[:2,None],-q,-s))
    # For evaluation, compute both potential continuations. Only the chosen one can determine payoff.
    assert all(np.isfinite(a).all() for a in [first,last,renamed])
    return first,last,renamed
def tapes(u,old,nets):
    result=[score(u,c,*w) for c,w in zip(old,nets)]
    return dict(**u,old=old,**dict(zip(['first','last','renamed'],map(np.stack,zip(*result)))))
def choose(row,i,k):
    n=len(row['q']);f=FEES[k]
    g=row['first'][i,k];h=row['last'][i]
    ent=g.argmax(-1);fin=h.argmax(-1);v=ent[:2]
    oracle=np.array([1,0])[:,None]
    p=np.array([.2,.8])[:,None]
    exact=np.hstack([4*p,2.5+0*p,2.5+1.5*p-f]).argmax(-1)[:,None]
    def route(first,end):
        first=np.broadcast_to(first,(2,n))
        return np.stack([np.broadcast_to(first[:,None,:],(2,2,n)),np.where(first[:,None,:]==2,end,first[:,None,:])]).astype('i1')
    return {'native':route(v,fin[:2]),'D32':route(row['old'][i].argmax(-1),oracle),
        'reserve':route(1,oracle),'wait':route(0,oracle),'check':route(2,oracle),
        'plan_rule':route(exact,oracle),'neutral':route(ent[4],fin[4]),
        'inverted':route(v,fin[:2,::-1]),'no_probe':route(g[:2,:,:2].argmax(-1),oracle)}
def payoff(actions,f,bits):
    first,last=actions
    known=np.array([0,1])[None,:,None]
    assert np.isin(last,[0,1]).all()
    cost=(first==2)*f
    known_pay=np.where(last==1,2.5,4.)
    unknown=(last==0)&(known==0)
    return np.where(unknown,0.,known_pay)-cost,np.where(unknown,4.*bits,known_pay)-cost
def one(b,L,nets):
    u=make(rng(b,L),128,L)
    data=tapes(u,prior(u),nets)
    save('test%d_%d'%(b,L),**data)
if __name__=='__main__':
    check('LOCK.sha256')
    nets=[(model(1,s),model(2,s)) for s in SEEDS]
    for b in BLOCKS:
        for lens in GROUPS.values():
            for L in lens:one(b,L,nets)
        print(b,'stored',flush=True)
