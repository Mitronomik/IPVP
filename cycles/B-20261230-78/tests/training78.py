"""Check training distribution, current outcome isolation and derivative."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train78 import np,sample,forward,objective,init
rng = np.random.default_rng(7811)
a,b,c,t,v = sample(rng,8192)[3]
assert (t>=10).all() and (t<=22).all() and (v-t>=12).all() and (v-t<=24).all()
assert len(np.unique(a*16+b*4+c))==64
mix = np.bincount(a^c)/len(a)
assert np.max(abs(mix-[.5625,.1875,.1875,.0625]))<.025
m = init(rng)
x,r,_,_ = sample(rng,4)
e,g = objective(m,x,r)
errors = []
for k,v in m.items():
    for _ in range(4):
        d = rng.normal(size=v.shape)
        def trial(a):
            return objective(dict(m,**{k:v+a*1e-5*d}),x,r)[0]
        errors.append(abs((trial(1)-trial(-1))/2e-5-(g[k]*d).sum()))
assert max(errors)<1.e-7
h = forward(m,x)[0]
x[36:] = 0
np.testing.assert_array_equal(h[:37],forward(m,x)[0][:37])
print('All 64 regime triples, flip masks',mix,'max derivative error',max(errors),'prefix OK')
