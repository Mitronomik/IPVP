from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train79 import np,init,sample,objective,inputs,evidence,observe
rng = np.random.default_rng(7911)
e = sample(rng,5)
x,a,r = inputs(e)
errors = []
for dim in (1,2):
    m = init(88,dim)
    _,g = objective(m,x,a,r,e.reshape(-1,4))
    for k,v in m.items():
        for _ in range(4):
            d = rng.normal(size=v.shape)
            def trial(z):
                return objective(dict(m,**{k:v+1.e-5*z*d}),x,a,r,e.reshape(-1,4))[0]
            errors.append(abs((trial(1)-trial(-1))/2e-5-(g[k]*d).sum()))
assert max(errors)<1.e-7
e[36:] = 0.
np.testing.assert_array_equal(x[:37*5],inputs(e)[0][:37*5])
for bits in np.ndindex(2,2,2,2):
    raw = np.array([bits])
    for pick in range(4):
        for fault in (0,1):
            sensor = np.full_like(raw,fault)
            act = np.array([pick])
            _,loss,diff = observe(raw,sensor,raw!=sensor,act)
            obs = evidence(act,loss,diff)[0]
            assert obs[0]==(.5-sum(bits[:2]))/.15 and obs[3]==loss.sum()
print('Both gradients, prior-only windows, reconstruction of source errors OK. Max error',max(errors))
