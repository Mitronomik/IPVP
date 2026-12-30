"""B79. Learn archive weights using only realized, paid histories."""
from pathlib import Path
import sys, io, json, zipfile
ROOT = Path(__file__).resolve().parents[1]
B78 = ROOT.parent/'B-20261230-78'
from scipy.special import expit
B76 = ROOT.parent/'B-20261230-76'
sys.path.insert(0,str(B76/'src'))
from train76 import (np,T,B,STEPS,RUNS,I,SIGN,SENSOR,sha,read,rates,potential,
                     observe,step)
from baseline76 import benefit,rule
STORE = ROOT/'artifacts'
OUT = ROOT/'results'
L = 128
N = L*4
PANELS = ('test','confirm')


def seal(name,data,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        with zipfile.ZipFile(path,'x') as z:
            def add(n,b):
                z.writestr(zipfile.ZipInfo(n),b,compress_type=zipfile.ZIP_DEFLATED)
            add('metadata.json',json.dumps(meta,sort_keys=True).encode())
            for key,a in sorted(data.items()):
                b = io.BytesIO()
                np.save(b,a,allow_pickle=False)
                add(key+'.npy',b.getvalue())
    h,d = read(path)
    assert h==meta and set(d)==set(data)
    for k,a in data.items():
        np.testing.assert_array_equal(a,d[k])
    print(name,sha(path),flush=True)


HIDDEN = 24


def evidence(a,loss,diff):
    """Sufficient sums for the two estimates. Input is available after execution."""
    reversed_advice = (I==a[...,None])&diff[...,None]
    mistake = loss>0
    original = mistake^reversed_advice
    # Positive signal means B should be checked (A has fewer errors), or + is costlier.
    source = (.5-original[...,:2].sum(-1))/.15
    sign = (SIGN^reversed_advice)*2-1
    severity = ((loss==6)-.22*mistake)*sign/.18
    return np.stack((source,severity.sum(-1),np.full_like(source,2),mistake.sum(-1)),axis=-1)


def windows(prefix,t):
    def stats(x):
        count = x[...,2:]
        mean = np.clip(x[...,:2]/(2+count),-1.5,1.5)
        return mean,np.concatenate((mean,count/16),axis=-1)
    def at(j):
        return prefix[np.maximum(j,0)]
    a,f = stats(at(np.minimum(t,12)))
    r,g = stats(at(t)-at(t-10))
    _,prev = stats(at(t-10)-at(t-20))
    _,short = stats(at(t)-at(t-4))
    return np.concatenate((f,g,prev,short),axis=-1),a,r


def inputs(e):
    p = np.zeros((len(e)+1,*e.shape[1:]))
    p[1:] = e.cumsum(0)
    return tuple(z.reshape(-1,z.shape[-1]) for z in windows(p,np.arange(len(e))))


def sample(rng,n):
    t = np.arange(T)[:,None]
    onset = rng.integers(10,23,n)
    turn = onset+rng.integers(12,25,n)
    initial = rng.integers(4,size=n)
    middle = rng.integers(4,size=n)
    mask = (rng.random(n)>=.75)*2+(rng.random(n)>=.75)
    regime = np.where(t<onset,initial,np.where(t<turn,middle,initial^mask))
    env = potential(*rates(regime<2,regime%2),rng.random((3,T,n,4)))
    a = rng.integers(4,size=(T,n))
    _,loss,diff = observe(*env,a)
    return evidence(a,loss,diff)


def init(k,dim):
    rng = np.random.default_rng([7901,k])
    return dict(w=rng.normal(0,.35,(16,HIDDEN)),b=rng.normal(0,.35,HIDDEN),
                y=rng.normal(0,.20,(HIDDEN,dim)),d=np.zeros(dim))


def gate(m,x):
    return expit(np.tanh(x @ m['w']+m['b']) @ m['y']+m['d'])


def objective(m,x,early,recent,e):
    h = np.tanh(x @ m['w']+m['b'])
    g = expit(h @ m['y']+m['d'])
    pred = recent+g*(early-recent)
    n = e[:,2:]
    target = e[:,:2]/np.maximum(n,1)
    err = pred-target
    # Within-step mean squared prediction error, weighted by number observed.
    scale = n/np.array([2.,1.])/len(n)
    v = .5*(scale*err**2).sum()
    grad = scale*err*(early-recent)
    if g.shape[1]==1:
        grad = grad.sum(1,keepdims=True)
    dz = grad*g*(1-g)
    dh = (dz @ m['y'].T)*(1-h*h)
    return v,dict(w=x.T @ dh,b=dh.sum(0),y=h.T @ dz,d=dz.sum(0))


def fit(k,mode):
    rng = np.random.default_rng([7900,k])
    nets = [init(k,dim) for dim in (2,1)]
    u,v = [[{key:np.zeros_like(z) for key,z in m.items()} for m in nets] for _ in range(2)]
    trace = np.empty((STEPS,2))
    for i in range(1,STEPS+1):
        e = sample(rng,B)
        x,early,recent = inputs(e)
        for j,m in enumerate(nets):
            trace[i-1,j],grad = objective(m,x,early,recent,e.reshape(-1,4))
            for key,z in grad.items():
                u[j][key] = .9*u[j][key]+.1*z
                v[j][key] = .999*v[j][key]+.001*z*z
                m[key] -= .006*(u[j][key]/(1-.9**i))/(np.sqrt(v[j][key]/(1-.999**i))+1.e-8)
    data = {tag+'_'+key:z for tag,m in zip(('two','one'),nets) for key,z in m.items()}
    seal(f'fit_{k}',dict(**data,trace=trace),dict(run=k,steps=STEPS,batch=B,hidden=HIDDEN,
        base=sha(B76/'src/train76.py'),previous=sha(B78/'artifacts'/f'fit_{k}.zip')),mode)


def tune(mode):
    e = sample(np.random.default_rng(7902),2048)
    _,a,r = inputs(e)
    target = e.reshape(-1,4)
    num,n = target[:,:2],target[:,2:]
    grid = []
    for weight in np.linspace(0,1,21):
        pred = r+weight*(a-r)
        loss = .5*(n/np.array([2.,1.])*(pred-num/np.maximum(n,1))**2).sum()/len(n)
        grid.append([weight,loss])
    z = np.array(grid)
    seal('constant',dict(grid=z,best=z[z[:,1].argmin(),:1]),dict(seed=7902,n=2048),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    for k in RUNS:
        fit(k,mode)
    tune(mode)
