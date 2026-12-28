from learn import *
w=init(901)
x=X[:35]
t=np.arange(140).reshape(35,4)%2
weight=np.ones(35)/35
_,grads=gradient(x,w,weight,t)
for i,p in enumerate(w):
    direction=np.sin(np.arange(p.size).reshape(p.shape))
    orig=p.copy()
    p[:]=orig+1.e-5*direction
    a=gradient(x,w,weight,t)[0].sum()
    p[:]=orig-1.e-5*direction
    b=gradient(x,w,weight,t)[0].sum()
    p[:]=orig
    gap=abs((a-b)/2.e-5-(direction*grads[i]).sum())
    assert gap<1.e-7
    print(i,gap)
assert len(states)==4845 and (child>=0).all()
z=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
assert np.array_equal(np.abs(z.sum(1))-1,z.prod(1))
print('State graph, gradient and product identity OK')
