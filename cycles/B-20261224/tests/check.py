from model import *
from oracles import checks
import json,time
print(json.dumps(checks()))
for fun in (b0,b5):
 net=Net(888); st=time.time()
 for j in range(20):
  r=fun(net,np.random.default_rng(j))
  g={k:v.copy() for k,v in net.g.items()}
  fun(net,rec=r)
  assert all(np.array_equal(g[k],net.g[k]) for k in g)
  net.step()
 print(fun.__name__,'replay identical, sec/batch', round((time.time()-st)/40,6))
net=Net(917,4,'float64')
r=np.random.default_rng(42)
x=r.normal(size=(6,9,2));v=r.normal(size=(9,2));q=r.normal(size=(9,1))
def loss():
 h,c=net.gru(x,grad=True);l,a=net.value(h)
 net.zero();net.g['R']+=h.T@q;net.g['t']+=q.sum(0)
 net.back(net.dvalue(h,a,v)+q@net.p['R'].T,c)
 return (l*v).sum()+((h@net.p['R']+net.p['t'])*q).sum()
loss(); grad={k:v.copy() for k,v in net.g.items()}
err=[]
for k,w in net.p.items():
 for i in np.ndindex(w.shape):
  val=w[i];w[i]=val+1e-5;left=loss();w[i]=val-1e-5;right=loss();w[i]=val
  err.append(abs((left-right)/2e-5-grad[k][i]))
assert max(err)<1e-7
print('max gradient error',max(err))
# Mask, query ordering, symmetry and absence of target inputs.
for fun in (b0,b5):
 net=Net(100)
 rec=fun(net,np.random.default_rng(312))
 a={k:v.copy() for k,v in net.g.items()}
 if fun==b0:
  fun(net,rec=rec^(np.uint32(1)<<26))
  for k in ['V','F','v','f']:assert np.array_equal(a[k],net.g[k])
  assert (open_input(np.zeros(4,bool),np.ones(4))==0).all()
  flip=((rec&4095)<<12)|((rec>>12)&4095)|((rec&0xff000000)^np.uint32(5<<24))
  fun(net,rec=flip)
  for k in a:assert np.allclose(a[k],net.g[k],atol=1e-6)
 else:
  fun(net,rec=rec,blind=True); a={k:v.copy() for k,v in net.g.items()}
  fun(net,rec=rec^np.uint32(0xff00),blind=True)
  assert all(np.array_equal(a[k],net.g[k]) for k in a)
print('direction, masking and label checks OK')
