"""Predict agreement with a read-only record from the next realized signal."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
B79 = ROOT.parent/'B-20261230-79'
sys.path.insert(0,str(B79/'src'))
import train79 as prev
from train79 import (np,sha,read,observe,evidence,potential,rates,windows,inputs,
                     T,B,STEPS,RUNS,N,L,PANELS,B76)
STORE = ROOT/'artifacts'
OUT = ROOT/'results'
EPS = 1.e-12


def seal(name,data,meta,mode):
    # Reuse the write-once format while leaving the B79 source intact.
    old = prev.STORE
    try:
        prev.STORE = STORE
        prev.seal(name,data,meta,mode)
    finally:
        prev.STORE = old


def features(x):
    v = x.reshape(-1,4,2,2).transpose(0,3,2,1).copy()
    a = v[:,:,0,0]
    sign = np.where(abs(a)>EPS,np.sign(a),0.)
    v[:,:,0,:] *= sign[:,:,None]
    typ = np.broadcast_to(np.array([-1.,1.])[None,:,None],sign.shape+(1,))
    return np.concatenate([v.reshape(-1,2,8),typ],2).reshape(-1,9),sign


def init(k):
    rng = np.random.default_rng([8001,k])
    return dict(w=rng.normal(0,.35,(9,16)),b=rng.normal(0,.35,16),
                y=rng.normal(0,.20,16),d=np.zeros(1))


def forecast(m,f):
    h = np.tanh(f @ m['w']+m['b'])
    return h,h @ m['y']+m['d']


def access(m,x):
    f,s = features(x)
    _,v = forecast(m,f)
    return (v.reshape(s.shape)>EPS)&(s!=0)


def objective(m,x,e):
    f,s = features(x)
    h,pred = forecast(m,f)
    n = e[:,2:]
    truth = s*e[:,:2]/np.maximum(n,1)
    scale = ((s!=0)*n/np.array([2.,1.])/len(n)).ravel()
    err = pred-truth.ravel()
    dz = scale*err
    dh = dz[:,None]*m['y']*(1-h*h)
    grad = dict(w=f.T @ dh,b=dh.sum(0),y=h.T @ dz,d=dz.sum(keepdims=True))
    return .5*(err @ dz),grad


def sample(rng):
    t = np.arange(T)[:,None]
    first = rng.integers(12,21,B)
    second = first+rng.integers(12,29,B)
    a,b,c = rng.integers(4,size=(3,B))
    mode = np.where(t<first,a,np.where(t<second,b,c))
    env = potential(*rates(mode<2,mode%2),rng.random((3,T,B,4)))
    action = rng.integers(4,size=(T,B))
    _,loss,diff = observe(*env,action)
    return evidence(action,loss,diff)


def fit(k,mode):
    rng = np.random.default_rng([8000,k])
    m = init(k)
    u,v = [{key:np.zeros_like(z) for key,z in m.items()} for _ in range(2)]
    trace = np.empty(STEPS)
    for i in range(1,STEPS+1):
        e = sample(rng)
        x,_,_ = inputs(e)
        trace[i-1],grad = objective(m,x,e.reshape(-1,4))
        for key,z in grad.items():
            u[key] = .9*u[key]+.1*z
            v[key] = .999*v[key]+.001*z*z
            m[key] -= .006*(u[key]/(1-.9**i))/(np.sqrt(v[key]/(1-.999**i))+1.e-8)
    seal(f'fit_{k}',dict(**m,trace=trace),dict(run=k,steps=STEPS,batch=B,
         seed=[8000,k],init=[8001,k],source=sha(B79/'src/train79.py'),
         base=sha(B76/'src/train76.py')),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    for k in RUNS:
        fit(k,mode)
