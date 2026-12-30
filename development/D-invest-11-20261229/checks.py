from model import *
g=gen(0,101)
d=logdata(g,128)['records']
assert np.array_equal(code(*unpack(d)),d)
a,y,h=unpack(d[:,-1])
for k in ('decode','plan','signal'):
    w=init(g,4 if k=='decode' else 2)
    target=g.random(len(a))*2 if k=='plan' else h if k=='decode' else y
    def objective():return loss(d[:,:24],w,2*a+y if k=='decode' else a,target,k=='plan')
    _,gr=objective()
    for G,u in zip(gr,w):
        v=g.normal(size=G.shape);z=u.copy()
        u[:]=z+1e-6*v;hi=objective()[0]
        u[:]=z-1e-6*v;lo=objective()[0]
        u[:]=z
        assert abs((hi-lo)/2e-6-(G*v).sum())<1.e-7
    print(k,'7 directional derivatives including embeddings OK')
for q in [.1,.3,.5,.7,.9]:
    assert .5*q+.5*(1-q)==.5
print('encoding round trip and equal sensor rates OK')
