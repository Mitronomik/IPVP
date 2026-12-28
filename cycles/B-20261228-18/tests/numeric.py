from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from monitor import *
rng=np.random.default_rng(180131)
for i in range(len(POOL)):
    p=parent(i)
    features=rng.normal(size=(8,4,9))
    x=features[:,:,:6]
    ref=np.tanh(x@p[:30].reshape(6,5)+p[30:35])@p[35:40]+x@p[40:]
    np.testing.assert_allclose(score(expand(p)[None],features[None])[0],ref,rtol=0,atol=1.e-12)
# Artificial policies, no parent or test series, one world with all arms stale every step.
d=np.zeros((len(MODES),D))
d[:,55+7]=-1.
arms=simulate(d,np.zeros((len(d),2,HIST,4)),np.ones((2,4),'u1'),np.array([3,5],'i2'),
              np.ones((2,T,4),bool),modes=MODES,prob=np.ones((2,T,4)))
for k in range(len(MODES)):
    for j,b in enumerate((3,5)):
        assert arms['spent'][k,j].sum()==b
        assert arms['mistakes'][k,j]==4*T-b
        assert arms['corrected'][k,j].sum()==b
        assert arms['remaining'][k,j]==0
test=np.zeros((1,1,HIST,4))
fee=np.full((1,4),2,'i2')
silent=simulate(np.zeros((1,D)),test,fee,np.array([1],'i2'),np.zeros((1,T,4),bool))
assert silent[0,0]==0
assert simulate(np.zeros((1,D)),test,fee,np.array([1],'i2'),np.ones((1,T,4),bool))[0,0]==4*T
print('OK: 24 exact parent mappings to 1e-12 tolerance, all-stale, clear and insufficient-credit synthetic traces.')
