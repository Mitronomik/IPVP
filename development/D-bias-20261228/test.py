from plan import *
w=init(91)
x=np.arange(63*6).reshape(63,6)%7
x[:,4:]=x[:,4:]%2
l,ds=grad(x,w)
for i,z in enumerate(w):
    a=np.cos(np.arange(z.size).reshape(z.shape))
    orig=z.copy()
    z[:]=orig+1e-5*a
    plus=grad(x,w)[0]
    z[:]=orig-1e-5*a
    minus=grad(x,w)[0]
    z[:]=orig
    delta=abs((plus-minus)/2e-5-(ds[i]*a).sum())
    assert delta<1e-8
    print(i,delta)
states,ix,kids=graph()
q=plan(np.full((len(states),2),.2),kids)
for i,a in enumerate(q):np.testing.assert_allclose(a,(i+1)*.2)
assert (states[kids]==states[:len(kids),None]+np.eye(4)[None]).all()
print('bindings, gradients, graph, constant backup OK')
