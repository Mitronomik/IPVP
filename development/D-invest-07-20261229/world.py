from model import *
N=512
TIME=np.arange(1,49)
WORLDS={'stable':(49,48),'early':(9,48),'middle':(21,48),'late':(33,48),'return':(9,24)}
def draw():
    g=gen(0,1);shape=(N,48)
    q=g.integers(0,2,shape)
    h=g.binomial(48,.2,shape)
    native=g.binomial(64,.2,shape)
    repeat=g.binomial(128,.2,shape)
    shock=g.random(shape)
    alt=np.stack([g.binomial(64,p,shape) for p in (.37,.03)])
    fut=g.binomial(256,.2,shape)
    other=np.stack([g.binomial(256,p,shape) for p in (.37,.03)])
    rank=gen(0,3).random(shape).argsort(1).argsort(1)
    save('potential',q=q,h=h,native=native,repeat=repeat,shock=shock,alt=alt,fut=fut,other=other,rank=rank)
def realize(d,world):
    begin,end=WORLDS[world]
    high=(TIME>=begin)&(TIME<=end)
    good=d['shock']<np.where(high,.7,.03)
    y=np.where(good,d['alt'][1],d['alt'][0])
    f=np.where(good,d['other'][1],d['other'][0])
    return good,y,f
def schedule(w,gap,u):
    n=len(u)
    x=start(n);t=np.zeros(n,int)
    a=np.full((n,12),-1,dtype='i1')
    act=np.zeros((n,48),dtype='u1')
    probs=np.zeros((n,12,6))
    for k in range(12):
        ok=t<48
        p=policy(x,w)[-1]
        draw=(u[:,k,None]>=p.cumsum(1)).sum(1)
        a[ok,k]=draw[ok];probs[ok,k]=p[ok]
        t=t+DELAY[draw]
        i=np.flatnonzero(t<=48)
        act[i,t[i]-1]=2
        data=np.zeros(n)
        data[i]=gap[i,t[i]-1]
        x=update(x,data,np.minimum(t,48),k+1)
    return act,a,probs
def legacy(d,s):
    h,q=d['h'],d['q']
    first=old(s,1);last=old(s,0)
    x=np.stack((2*q-1,(h/48-.4)/.2,h*0.-.75),axis=-1)
    r=fwd(x,first)[2].argmin(-1)
    r[(r>0).cumsum(1)>12]=0
    z=q*0.
    obs=(d['repeat']/128-.4)/.2
    z1=np.stack((q*2-1,(h/48-.4)/.2,z,1+z,z,(1-q)*obs,q*obs),axis=-1)
    z0=np.stack((q*2-1,(h/48-.4)/.2,1+z,z,z,z,z),axis=-1)
    return r,fwd(z1,last)[2].argmin(-1),fwd(z0,last)[2].argmin(-1)
