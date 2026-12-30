"""Scorer and exact gradient of the ordered sample log probability."""
from net import *
def top(a,k=8):
    return np.argsort(-a,axis=-1,kind='stable')[...,:k]
def mask(a,ix):
    m=np.zeros(a.shape,bool)
    np.put_along_axis(m,ix,True,axis=-1)
    return m
def state(a):
    return np.zeros_like(a),np.zeros_like(a),np.full_like(a,-COST)
def update(mem,chosen,paid):
    count,total,last=mem
    assert np.isfinite(paid).all() and chosen.sum()==len(paid)
    count[chosen]+=1
    total[chosen]+=paid
    last[chosen]=paid
def inputs27(a,mem,left,blind=False):
    count,total,last=mem
    mean=np.divide(total,count,out=np.full_like(a,-COST),where=count>0)
    return np.stack([*[np.clip(t/.05,-5,5) for t in (a,mean,last)],
        (count/3)*(not blind),(count>0)&(not blind),np.full_like(a,left/2)],-1)
def start(s):
    r=rng(s,10);w=[]
    for i,j in [(6,16),(16,8),(8,1)]:
        h=np.sqrt(6/(i+j))
        w.extend([r.uniform(-h,h,(i,j)),np.zeros(j)])
    return w
def predict27(x,w):
    a=np.tanh(x@w[0]+w[1]);b=np.tanh(a@w[2]+w[3])
    return (b@w[4]+w[5])[...,0],(x,a,b)
def pg(z,ix):
    # Probability of the ordered top eight under independent Gumbel noise
    temp=z.copy();u=np.zeros_like(z);ll=np.zeros(len(z))
    rr=np.arange(len(z))
    for j in ix.T:
        ex=np.exp(temp-temp.max(1,keepdims=True));p=ex/ex.sum(1,keepdims=True)
        ll+=np.log(p[rr,j]);u-=p;u[rr,j]+=1
        temp[rr,j]=-np.inf
    return ll,u
def back(cache,w,deriv):
    x,a,b=[t.reshape(-1,t.shape[-1]) for t in cache]
    d=deriv.reshape(-1,1)
    h=(d@w[4].T)*(1-b*b)
    f=(h@w[2].T)*(1-a*a)
    return [x.T@f,f.sum(0),a.T@h,h.sum(0),b.T@d,d.sum(0)]
def pack(w):
    return np.concatenate([t.ravel() for t in w])
def unpack(t):
    return [a.reshape(b.shape).copy() for a,b in zip(np.split(t,[96,112,240,248,256]),start(0))]
def gradient_check():
    rr=rng(0,42);w=start(22)
    x=rr.normal(size=(4,24,6));r=rr.normal(size=4)
    z,c=predict27(x,w);ix=top(z+rr.gumbel(size=z.shape))
    ll,u=pg(z,ix)
    assert np.max(abs(u.sum(1)))<1e-12
    g=pack(back(c,w,u*r[:,None]))
    t=pack(w)
    def f(t):return pg(predict27(x,unpack(t))[0],ix)[0]@r
    numeric=np.array([(f(t+q)-f(t-q))/2e-5 for q in np.eye(len(t))*1e-5])
    err=max(abs(g-numeric));assert err<1e-7
    print(len(g),'gradient check',err)
if __name__=='__main__':gradient_check()
