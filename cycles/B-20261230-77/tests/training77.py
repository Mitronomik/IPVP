"""Check training distribution, current outcome isolation and derivative."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train77 import np,sample,forward,objective,init,DURATIONS
rng = np.random.default_rng(7711)
s = sample(rng,2048)[3]
changes = np.count_nonzero(s[1:]!=s[:-1],axis=0)
assert set(changes)=={0,1,2,3}
lengths = {np.flatnonzero(r[1:]!=r[:-1])[-2:].dot([-1,1]) for r in s[:,changes==3].T}
assert lengths==set(DURATIONS) and 6 not in lengths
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
x[42:] = 0
np.testing.assert_array_equal(h[:43],forward(m,x)[0][:43])
print('Train durations',sorted(map(int,lengths)),'max derivative error',max(errors),'prefix OK')
