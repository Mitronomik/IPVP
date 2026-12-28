from world import *
w=init(123)
x=(np.arange(77).reshape(11,7)**3+np.arange(77).reshape(11,7))%17
loss,ds=cost_grad(x,w)
for i,p in enumerate(w):
    direction=np.cos(np.arange(p.size).reshape(p.shape))
    original=p.copy()
    p[:]=original+1e-5*direction
    a=cost_grad(x,w)[0]
    p[:]=original-1e-5*direction
    b=cost_grad(x,w)[0]
    p[:]=original
    delta=abs((a-b)/2e-5-(ds[i]*direction).sum())
    assert delta<1e-8
    print(i,delta)
toy=draw(np.random.default_rng(123),16,40,False)
for case in ('B','C','scatter','dead','stable','main','reverse','restore'):
    g,e=panel(toy,case)
    assert e.shape==(120,16,3) and np.isin(e,[0,1]).all()
    assert np.all(np.sort(g.reshape(40,3,16),axis=1)==np.arange(3)[None,:,None])
assert np.array_equal(panel(toy,'scatter')[1],panel(toy,'main')[1])
assert np.array_equal(panel(toy,'C')[1][:,:,0],panel(toy,'B')[1][:,:,0])
print('Synthetic checks OK')
