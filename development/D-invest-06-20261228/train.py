from model import *
import platform,sys
def sample(g,n,end):
    bit=lambda:g.integers(0,2,n,dtype=np.uint8)
    q=bit();hi=bit();large=bit()
    b=np.where(hi,.56,.24)
    gap=np.where(large,.20,.14)
    wrong=g.random(n)<np.where(hi,.5,.03)
    alt=b+np.where(wrong,-gap,gap)
    price=g.integers(0,4,n,dtype=np.uint8)
    c=np.array([.015,.035,.21,.25])[price]
    h=g.binomial(48,b).astype('u1')
    r=g.integers(0,3,n,dtype='u1')
    # Only the assigned trial is observed.
    ns=np.where(r[:,None]==2,64,np.where((r[:,None]==1)&(q[:,None]==np.arange(2)),128,0))
    y=g.binomial(ns,np.where(q[:,None]==np.arange(2),b[:,None],alt[:,None])).astype('u1')
    last=end_x(q,h,r,y)
    a=bit() if end is None else forward(last,end)[2].argmin(1).astype('u1')
    f=g.binomial(256,np.where(q==a,b,alt)).astype('u2')
    loss=f/256+.01*(q!=a)
    journal=dict(q=q,high=hi,large=large,wrong=wrong,price=price,h=h,r=r,y=y,a=a,f=f)
    if end is None:return journal,last,a,(loss-.4)/.2
    return journal,first_x(q,h,c),r,(loss+c*(r!=0)-.4)/.2
def learn(s,stage,end):
    g=gen(s,stage)
    w=initialize(g,stage)
    orig=[t.copy() for t in w]
    n=65536
    j,x,action,y=sample(g,n,end)
    save(f'log{s}_{stage}',**j)
    order=np.stack([g.permutation(n) for _ in range(12)]).astype('u2')
    save(f'order{s}_{stage}',order=order)
    m=[u*0 for u in w];v=[u*0 for u in w];curve=[]
    for t,i in enumerate(order.reshape(-1,256),1):
        loss,d=grad(x[i],w,action[i],y[i])
        step(w,m,v,d,t)
        curve.append([loss,np.sqrt(sum((a*a).sum() for a in d))])
    assert np.isfinite(curve).all() and all(np.isfinite(p).all() for p in w)
    save(f'net{s}_{stage}',curve=curve,**{f'initial{k}':a for k,a in enumerate(orig)},
         **{f'final{k}':a for k,a in enumerate(w)})
    print(s,stage,t,'loss by epoch',np.array(curve)[:,0].reshape(12,-1).mean(1),flush=True)
    return w
if __name__=='__main__':
    validate()
    print(sys.version,np.__version__,platform.machine(),platform.system())
    for s in SEEDS:
        end=learn(s,0,None)
        learn(s,1,end)
