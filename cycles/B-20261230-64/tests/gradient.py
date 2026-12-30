import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from compose import init,softgrad,np
rng = np.random.default_rng(646)
w = init(4,rng)
d = [rng.integers(4,size=(23,8)),*rng.integers(2,size=(3,23))]
g,_ = softgrad(w,*d)
errors = []
for k in w:
    for j in np.ndindex(w[k].shape):
        orig = w[k][j]
        w[k][j] = orig+1e-5
        a = softgrad(w,*d)[1]
        w[k][j] = orig-1e-5
        b = softgrad(w,*d)[1]
        w[k][j] = orig
        errors.append(abs((a-b)/2e-5-g[k][j]))
assert max(errors)<1e-7
print('Central difference checks',len(errors),'max absolute error',max(errors))
