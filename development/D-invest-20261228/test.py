from learn import *
tiny=[(.23,.75,1.),(.36,.5,0.),(.19,0.,1.)]
w=init(985)
t=Task((1,2,4,7),tiny)
obj,gs=t.objective(w)
for j,p in enumerate(w):
    direction=np.sin(np.arange(p.size).reshape(p.shape)+1.)
    old=p.copy()
    p[:]=old+1e-5*direction
    a=t.objective(w)[0]
    p[:]=old-1e-5*direction
    b=t.objective(w)[0]
    p[:]=old
    delta=abs((a-b)/2e-5-(gs[j]*direction).sum())
    print(j,delta)
    assert delta<1e-8
t=Task((1,),tiny)
for a,b in zip(t.objective(w)[1],t.objective(w,True)[1]):np.testing.assert_array_equal(a,b)
t=Task((3,7),tiny)
for p in w:p.fill(0)
assert abs(t.objective(w)[0]-5*(np.mean(np.array(tiny)[:,0])+.30)/2)<1e-12
print('Gradients, single-step equality, fair-coin risk OK')
