from core import *
for func,w,x,y in [(loss,init(np.random.default_rng(991)),np.linspace(-1,1,24).reshape(4,3,2),np.arange(24).reshape(4,3,2)%2),
                    (qloss,initq(np.random.default_rng(992)),np.arange(80).reshape(5,16)/80,np.arange(10).reshape(5,2)/9)]:
    _,d=func(x,y,w)
    for i,p in enumerate(w):
        a=np.cos(np.arange(p.size)).reshape(p.shape)
        old=p.copy()
        p[:]=old+a*1e-5
        hi=func(x,y,w)[0]
        p[:]=old-a*1e-5
        lo=func(x,y,w)[0]
        p[:]=old
        diff=abs((hi-lo)/2e-5-(d[i]*a).sum())
        print(func.__name__,i,diff)
        assert diff<1e-7
