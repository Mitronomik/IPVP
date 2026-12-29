from model import *
from math import comb
N=512
T=np.arange(1,49)
WORLDS={'stable':(49,48)}
for start in (9,17,25):
    WORLDS[f'long{start}']=(start,48)
    for length in (6,12):WORLDS[f't{start}_{length}']=(start,start+length-1)
WORLDS['stress']=(9,28)
def draw():
    g=gen(0,2);shape=(N,48)
    q=g.integers(0,2,shape)
    h=g.binomial(48,.2,shape)
    a=g.binomial(64,.2,shape)
    shock=g.random(shape)
    b=np.stack([g.binomial(64,p,shape) for p in (.37,.03)])
    fut=g.binomial(256,.2,shape)
    other=np.stack([g.binomial(256,p,shape) for p in (.37,.03)])
    rank=gen(0,4).random(shape).argsort(1).argsort(1)
    save('potential',q=q,h=h,a=a,shock=shock,b=b,fut=fut,other=other,rank=rank)
def realize(d,world):
    begin,end=WORLDS[world]
    high=(T>=begin)&(T<=end)
    good=d['shock']<np.where(high,.7,.03)
    b=np.where(good,d['b'][1],d['b'][0])
    f=np.where(good,d['other'][1],d['other'][0])
    return good,b,f
def schedule(w,pred,gap,u,legacy=False):
    t=np.zeros(N,int);times=np.zeros((N,4));signal=times.copy()
    actions=np.full((N,12),-1,dtype='i1')
    act=np.zeros((N,48),dtype=bool)
    probs=np.zeros((N,12,6))
    for k in range(12):
        ok=t<48
        if legacy:
            x=np.column_stack((signal[:,:3]/12.8,times[:,:3]>0,1-t/48,np.full(N,1-k/12)))
        else:x=inputs(np.minimum(t,48),k,times,signal,pred)
        p=policy(x,w)[-1]
        draw=(u[:,k,None]>=p.cumsum(1)).sum(1)
        actions[ok,k]=draw[ok];probs[ok,k]=p[ok]
        t=t+DELAY[draw]
        i=np.flatnonzero(t<=48)
        act[i,t[i]-1]=True
        data=np.zeros(N)
        data[i]=gap[i,t[i]-1]
        times,signal=append(times,signal,t*(t<=48),data)
    return act,actions,probs
def forecasts(pred,gap,act):
    times=np.zeros((N,4));signal=times.copy()
    out=np.zeros_like(gap,dtype=float)
    for k in range(48):
        x=encode(np.full(N,k+1),times,signal)
        out[:,k]=sigmoid(fwd(x,pred)[-1][:,0])
        i=act[:,k]
        times[i],signal[i]=append(times[i],signal[i],np.full(i.sum(),k+1),gap[i,k])
    return out
def controls(d,gap,own,legacy,good):
    K=own.sum(1)
    even=np.zeros_like(own)
    for k in range(1,13):
        i=np.flatnonzero(K>=k)
        even[i,(48*k-1)//K[i]]=True
    random=d['rank']<K[:,None]
    assert np.array_equal(even.sum(1),K) and np.array_equal(random.sum(1),K)
    reactive=np.zeros_like(own)
    t=np.full(N,4)
    for k in range(12):
        ix=np.flatnonzero(t<=48)
        reactive[ix,t[ix]-1]=True
        t[ix]+=np.where(gap[ix,t[ix]-1]>0,1,4)
    return dict(own=own,evenK=even,randomK=random,never=np.zeros_like(own),
       periodic=np.broadcast_to(T%4==0,own.shape),D07=legacy,reactive=reactive,
       oracle=good&(good.cumsum(1)<=12))
def cost(d,good,f,route,switch):
    fee=.01*switch+.025*route
    risk=np.where(switch,np.where(good,.03,.37),.2)+fee
    actual=np.where(switch,f,d['fut'])/256+fee
    return risk,actual
def reference():
    def pmf(p):return np.array([comb(64,i)*p**i*(1-p)**(64-i) for i in range(65)])
    success=lambda x:np.tril(np.outer(pmf(.2),pmf(x)),-1).sum()
    return .365*success(.03)+.635*success(.37)
