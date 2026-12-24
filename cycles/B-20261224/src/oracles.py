import numpy as np
from math import comb
from fractions import Fraction as F
def dist(n):
    v=np.array([[.5,.5]])
    for i in range(n):
        t=v@np.array([[15,1],[1,15]])/16
        v=np.stack((t*np.array([5,3])/8,t*np.array([3,5])/8),1).reshape(-1,2)
    w=v.sum(1)
    assert abs(w.sum()-1)<1e-12
    return w,v[:,1]/w
def exact(n):
    a=[(1,1)]
    for _ in range(n):
        a=[(u*(15*x+y),v*(x+15*y)) for x,y in a for u,v in [(5,3),(3,5)]]
    s=sum(x+y for x,y in a)
    assert s==2*128**n
    t=0;z=0
    for _,w,m in sorted((F(max(x,y),x+y),x+y,max(x,y)) for x,y in a):
        z+=(2*t+w)*m;t+=w
    base=F(sum(max(x,y) for x,y in a),s)
    return list(map(float,(base,(1+base)/2,(1+F(z,s*s))/2)))
def checks():
    res={}
    for n in (1,8,12):
        w,p=dist(n);u=np.maximum(p,1-p);active=0.
        for j in range(0,len(p),64):
            active+=np.sum(w[j:j+64,None]*w[None,:]*(1+np.maximum(u[j:j+64,None],u[None,:]))/2)
        vals=exact(n)
        assert np.allclose(vals,[w@u,(1+w@u)/2,active],rtol=0,atol=1e-12)
        res['B0_window_'+str(n)]=vals
    assert np.allclose(res['B0_window_12'],[.69003167,.84501583,.87779730],atol=1e-7,rtol=0)
    assert abs(res['B0_window_8'][2]-.87512939)<1e-7
    a=F(4,5);b=F(1,2);c=F(13,20)
    val=sum(comb(8,k)*max((a**k*(1-a)**(8-k)+b**8)*c,a**(k+1)*(1-a)**(8-k)+b**9)/2 for k in range(9))
    val2=0.
    for i in range(256):
        pa=pb=.5
        for j in range(8):
            pa*=.8 if i>>j&1 else .2;pb*=.5
        val2+=max(pa*.8+pb*.5,(pa+pb)*.65)
    assert abs(val2-float(val))<1e-12 and float(val)==.69892898825
    res['B5a']=float(val)
    return res
