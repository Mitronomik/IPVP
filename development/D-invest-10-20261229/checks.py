from model import *
g=gen(0,777);d=logged(g,64);x=design(d);w=init(g)
assert x.shape==(64,51)
assert np.array_equal(design(dict(d,p=-1,H=-1,r=-1,j=-1,y=-1)),x)
for p in BASE+TEST:
    for r in range(1,p):
        assert np.all(np.array([120,240,360])%p!=r)
assert list(J[(J%5==2)&(J!=7)])==[2,12]
def f():return loss(x,w,d['j']-1,d['y'])
_,gr=f()
for G,u in zip(gr,w):
    v=g.normal(size=G.shape);z=u.copy()
    u[:]=z+1e-6*v;a=f()[0]
    u[:]=z-1e-6*v;b=f()[0]
    u[:]=z
    assert abs((a-b)/2e-6-(G*v).sum())<1.e-8
assert np.array_equal(decode([1,0],np.array([False,True])),[0,1])
print('All periods and phases blind on old grid; analytic example, input separation, six gradient directions and decoder sign verified')
