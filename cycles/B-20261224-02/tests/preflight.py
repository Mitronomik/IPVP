"""Execute before training X. Verify oracle, replay, loss gradients and impossible comparisons."""
import numpy as np
from three import Agent,world,pack,unpack,batch
from transfer import cases,evaluate,ties

def oracle(d,q=.85,c=.03):
    b,s,A,o=cases(d)
    value=np.full((len(b),4),.5)
    for a in range(3):
        value[:,a]=-c
        for y in range(2):
            z=np.where(b==y,q,1-q)*.5
            w=np.where(A[:,a]==y,q,1-q)*.5
            value[:,a]+=np.maximum(.5*(z+w),.1*z+.9*w)
    r=value[np.arange(len(s)),s]
    scores=[r.mean(),((value[:,:3].sum(1)-r)/2).mean(),*value[:,:3].mean(0)]
    assert np.max(np.abs(np.array(scores)-(.5+.4*(q-.5)*d/3-c)))<1e-10
    assert abs(value.max(1).mean()-(.5+max(0,.4*(q-.5)-c)*(d>0)))<1e-10
    return np.array([value.max(1).mean(),*scores,.5])
for d in range(4):
    print('D',d,oracle(d))
    oracle(d,q=.65);oracle(d,c=.17)
train=.25*oracle(0)+.75*oracle(1)
print('train, oracle / repeat / change / fixed 0 1 2 / skip',train)
assert np.all(train[0]>train[1:]) and train[1]>train[-1]
assert np.all(ties(np.array([[1.,2.,2.,0]]))==[0,.5,.5,0])
for kind in ['seq','split']:
    net=Agent(2541,kind,'float64')
    rng=np.random.default_rng(98)
    x,env=world(rng,256)
    obs,loss=batch(net,x,env=env)
    grad={k:v.copy() for k,v in net.g.items()}
    y,o=unpack(pack(x,obs))
    assert all(np.array_equal(a,b) for a,b in zip(x+obs,y+o))
    assert batch(net,y,observed=o)[1]==loss and all(np.array_equal(net.g[k],g) for k,g in grad.items())
    assert set(o[0])==set(range(4)) and np.all((x[2]!=x[0][:,None]).sum(1)<=1)
    errors=[]
    for k,v in net.p.items():
        direction=rng.normal(size=v.shape)
        direction/=np.linalg.norm(direction)
        initial=v.copy()
        eps=1e-5
        v[:]=initial+eps*direction
        plus=batch(net,y,observed=o)[1]
        v[:]=initial-eps*direction
        minus=batch(net,y,observed=o)[1]
        v[:]=initial
        errors.append(abs((plus-minus)/(2*eps)-(direction*grad[k]).sum()))
    assert max(errors)<1e-7
    evaluate(net)
    print(kind,'loss, replay and null checks OK, max directional error',max(errors))
