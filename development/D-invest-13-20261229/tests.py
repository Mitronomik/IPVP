from model import *
k=np.array([[-1]*16,[4]*8+[-1]*8,[3]*16,[6]*16],dtype='i1')
x=design(k,0,.02,.1)
assert x.shape==(4,35) and x[:,:32].tobytes()==design(k,64,0,.24)[:,:32].tobytes()
assert not np.array_equal(x[0],x[1]) and belief(k)[0]==.5
assert first(ref(0,np.arange(65)[None,:],.02,.1))[0]==17
assert np.max(ref(0,np.arange(65),.02,.24))<0
g=gen(100);w=init(g);y=np.array([.1,-.2,0.,.4])
obj,gr=loss(x,y,w)
for p,v in zip(w,gr):
    a=g.normal(size=p.shape);orig=p.copy()
    p[:]=orig+1.e-6*a;hi=loss(x,y,w)[0]
    p[:]=orig-1.e-6*a;lo=loss(x,y,w)[0]
    p[:]=orig
    assert abs((hi-lo)/2.e-6-(a*v).sum())<1.e-7
print('Synthetic checks OK')
