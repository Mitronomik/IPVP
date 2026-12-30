"""Differentiation, observability and no future evidence in the policy."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from train80 import np,init,sample,inputs,objective,features,access,evidence,observe
eq = np.testing.assert_array_equal
rng = np.random.default_rng(8010)
m = init(10)
a = rng.integers(4,size=100)
raw = rng.integers(2,size=(100,4))
checked = rng.integers(2,size=(100,4))
diff = raw!=checked
_,loss,d = observe(raw,checked,diff,a)
e = evidence(a,loss,d)
eq(e[:,0],(.5-raw[:,:2].sum(-1))/.15)
# Rescale all unrealized penalties only.
mask = np.arange(4)==a[:,None]
_,loss2,d2 = observe(raw*np.where(mask,6,1),checked*np.where(mask,1,6),diff,a)
eq(e,evidence(a,loss2,d2))
e = sample(rng)
x,early,r = inputs(e)
other = e.copy()
other[23:] = 0
eq(inputs(other)[0][:24*64],x[:24*64])
eq(early.reshape(64,64,2)[12:],np.broadcast_to(early[12*64:13*64],(52,64,2)))
f,s = features(x)
eq(f[:,0].reshape(-1,2),np.where(abs(early)>1.e-12,abs(early),0.))
# Each gate has access only to its own record.
alt = x.copy()
alt[:,::2] *= -2
eq(access(m,alt)[:,1],access(m,x)[:,1])
y = e.reshape(-1,4)
v,g = objective(m,x,y)
errs = []
for k in m:
    for idx in np.ndindex(m[k].shape):
        orig = m[k][idx]
        m[k][idx] = orig+1.e-5
        plus = objective(m,x,y)[0]
        m[k][idx] = orig-1.e-5
        minus = objective(m,x,y)[0]
        m[k][idx] = orig
        errs.append(abs((plus-minus)/2.e-5-g[k][idx]))
assert max(errs)<1.e-7
print('OK. No future inputs or avoided penalties. Frozen archive. Isolated gates.')
print('Gradient entries',len(errs),'max error',max(errs))
