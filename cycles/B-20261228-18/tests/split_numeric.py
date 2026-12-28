from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from split import *
rng=np.random.default_rng(180131)
x=rng.normal(size=(6,15,4,3));p=rng.normal(size=(6,WIDTH))
for i in range(6):
    a=p[i]
    ref=np.tanh(x[i]@a[:9].reshape(3,3)+a[9:12])@a[12:15]+x[i]@a[15:18]+a[18]
    np.testing.assert_allclose(neural(p,x)[i],ref,rtol=0,atol=1.e-12)
par=np.zeros((2,2*WIDTH));par[1,18]=1.
loss=split_run(par,np.zeros((2,1,HIST,4)),np.ones((1,4),'i2'),np.array([6],'i2'),np.ones((1,T,4),bool))
assert loss[:,0].tolist()==[384,378]
print('OK: both component maps, never-inspect, all-inspect and hard budget.')
