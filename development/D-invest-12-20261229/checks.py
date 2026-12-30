from train import *
g=gen(0,707)
d=generate(g,768)
assert set(d['kind'])==set(range(4))
k=np.where(d['mask'],d['k'][:,:32],-1)
x=memory(k)
assert np.all(x[:,::2]==(k>=0))
assert np.all(x[:,1::2]==np.where(k>=0,.25*k-1,0))
assert np.all(x[:,1::2][k<0]==0)
w=init(g);y=d['k'][:,-1]/8.
def objective():return loss(x,y,w)
_,gr=objective()
for G,u in zip(gr,w):
    v=g.normal(size=G.shape);z=u.copy()
    u[:]=z+1e-6*v;hi=objective()[0]
    u[:]=z-1e-6*v;lo=objective()[0]
    u[:]=z
    assert abs((hi-lo)/2e-6-(G*v).sum())<1.e-7
b=update(.5,np.array([-1,4]))
assert b[0]==.5 and np.isclose(b[1],.04+.92*.84**4/(1+.84**4))
assert emp(np.array([[-1,-1],[4,-1],[8,4]])).tolist()==[.6,.5,.75]
print('Mask inputs, six gradient directions, empty and 4/8 updates, empirical rule OK')
