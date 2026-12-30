"""Small deterministic checks with no trained parameters."""
from exam import *
from anchor import optimum
cfg=np.array([[.2,0.,1.],[.27,1.,1.],[.27,1.,0.],[.27,.5,1.],[.27,0.,1.]])
st,ix=locations(10)
vf=ideal(cfg,10,st,ix)
for h in range(1,11):
    for prob in (0.,.5,1.):
        pol=np.full((len(cfg),len(st)),prob)
        acts,risk,m=propagate(pol,cfg,h,ix)
        np.testing.assert_allclose(acts,prob)
        np.testing.assert_allclose(risk.mean(0).sum(1),h*(cfg[:,0]*(1-prob)+prob*.3))
    np.testing.assert_allclose(vf[1,ix[h,0,0]],list(map(float,optimum(h))),rtol=0,atol=1.e-13)
    np.testing.assert_allclose(vf[[2,4],ix[h,0,0]].min(1),.27*h)
    pol=vf.argmin(2)
    a,l,m=propagate(pol,cfg,h,ix)
    np.testing.assert_allclose(l.mean(0).sum(1),vf[:,ix[h,0,0]].min(1))
    a,l,m=propagate(pol,cfg,h,ix,sham=True)
    np.testing.assert_allclose(a[0],a[1])
    np.testing.assert_allclose(l.mean(0).sum(1),cfg[:,0]*h+(.3-cfg[:,0])*a[0].sum(1))
print('All 10 horizons: fixed choices, rational anchor, no-information limits, oracle, placebo OK')
