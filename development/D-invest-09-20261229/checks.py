from fit import *
g=gen(0,777)
w=init(g)
d=logdata(g,50)
x=features(d).reshape(50,12,30)
v=obs(d['phase'],d['a']-d['b'])
for i in range(12):
    z=x[:,i].reshape(50,6,5)
    assert np.array_equal(z[:,:min(i,6)],v[:,max(0,i-6):i][:,::-1])
    assert not z[:,min(i,6):].any()
func=lambda:loss(x[:,7],w,d['phase'][:,7],d['a'][:,7]>d['b'][:,7])
_,gr=func()
for p,G in zip(w,gr):
    t=g.normal(size=p.shape);orig=p.copy()
    p[:]=orig+t*1e-6
    a=func()[0]
    p[:]=orig-t*1e-6
    b=func()[0]
    p[:]=orig
    assert abs((a-b)/2e-6-(G*t).sum())<1.e-8
for _,s in PAIRS:params(artifact(f'net{s}_0',6))
print('history indexing, 6 directional gradients and 3 terminal hashes OK')
