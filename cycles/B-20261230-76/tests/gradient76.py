from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train76 import np,init,sample,objective,forward
rng = np.random.default_rng(7633)
m = init(rng)
x,r,_,_ = sample(rng,5)
e,g = objective(m,x,r)
errors = []
for k,v in m.items():
    for _ in range(5):
        d = rng.normal(size=v.shape)
        def trial(a):
            return objective(dict(m,**{k:v+a*1e-5*d}),x,r)[0]
        errors.append(abs((trial(1)-trial(-1))/2e-5-(g[k]*d).sum()))
assert max(errors)<1.e-7
h = forward(m,x)[0]
x[32:] = 0
np.testing.assert_array_equal(h[:33],forward(m,x)[0][:33])
print('Prefix invariance OK, max derivative error',max(errors))
