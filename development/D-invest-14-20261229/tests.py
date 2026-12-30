from experiment import *
g=gen(42,0)
x=g.normal(size=(R,4))
w=initialize(42)
w[2][:]=g.normal(0,.1,w[2].shape)
hidden,v=forward(w,x)
act=np.arange(R)%3
pay=g.normal(size=R)
new=[a.copy() for a in w]
update(new,x,hidden,v,act,pay)
def loss():
    y=forward(w,x)[1]
    return np.sum(.5*(y-pay[:,None])**2*(act[:,None]==np.arange(2)))
for p,q in zip(w,new):
    direction=g.normal(size=p.shape)
    ref=p.copy()
    p[:]=ref+1e-6*direction;hi=loss()
    p[:]=ref-1e-6*direction;lo=loss()
    p[:]=ref
    np.testing.assert_allclose((hi-lo)/2e-6,np.sum((p-q)*direction)/.025,rtol=1.e-6,atol=1.e-7)
    np.testing.assert_array_equal(q[act==2],p[act==2])
assert np.all(choose(forward(initialize(43),x)[1])==0)
a={'t':np.tile([1,24,25,40],(4,4)),'u':g.random((4,16,2,8))}
l=environment(a,'L');e=environment(a,'E')
assert (l['gain'][:,:8]==e['gain'][:,:8]).all()
assert (l['good'][0,8:12]==[[0,1],[0,1],[1,1],[1,1]]).all()
assert (e['good'][:,8:]!=l['good'][:,8:]).all()
print('Synthetic checks OK')
