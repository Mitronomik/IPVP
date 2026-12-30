"""Recurrent reward regression on exploratory histories. Time-major arrays."""
from pathlib import Path
import sys, io, json, zipfile, hashlib
import numpy as np
from scipy.special import expit
ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT/'artifacts'
OUT = ROOT/'results'
T,N,H,B,STEPS = 64,256,16,64,1000
RUNS = range(8)
I = np.arange(4)
E = np.eye(4)
SIGN = I%2
SENSOR = .05


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with zipfile.ZipFile(path) as z:
        old = json.loads(z.read('metadata.json'))
        data = {n[:-4]:np.load(io.BytesIO(z.read(n)),allow_pickle=False)
                for n in z.namelist() if n.endswith('.npy')}
    return old,data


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


def rates(source,price,scale=1.):
    # Conditional on the fixed sign of each recommendation.
    p = np.where(I<2,np.where(source[...,None],.40,.10),.25)
    c = np.where(price[...,None]==SIGN,3.,1.2)*np.asarray(scale)[...,None]
    return p,c


def potential(p,c,u):
    wrong = u[0]<p
    disagree = wrong^(u[1]<SENSOR)
    # A mistake can only be committed in one direction for a given true world.
    stakes = np.where(wrong,c,c[...,I^1])
    severity = 1+5*(u[2]<(stakes-1)/5)
    return wrong*severity,(wrong^disagree)*severity,disagree


def observe(raw,checked,conflict,a):
    chosen = I==a[...,None]
    loss = np.where(chosen,checked,raw)
    disagree = (chosen&conflict).any(-1)
    x = np.concatenate((loss/6,chosen,disagree[...,None]),axis=-1)
    return x,loss,disagree


def sample(rng,n):
    t = np.arange(T)[:,None]
    changed = t>=rng.integers(12,53,n)
    kind = rng.integers(3,size=n)
    s = (rng.random(n)<.5)^(changed&(kind==1))
    v = (rng.random(n)<.5)^(changed&(kind==2))
    p,c = rates(s,v)
    u = rng.random((3,T,n,4))
    raw,checked,diff = potential(p,c,u)
    a = rng.integers(4,size=(T,n))
    x,_,_ = observe(raw,checked,diff,a)
    return x,(raw-checked)/3,np.stack([s,v],axis=2),u


def init(rng):
    w = rng.normal(0,.27,(9+H,2*H))
    b = np.r_[np.zeros(H),np.full(H,-1.7)]
    return dict(w=w,b=b,y=rng.normal(0,.15,(H,4)),d=np.zeros(4))


def step(m,h,x):
    f = np.concatenate((x,h),axis=-1)
    r = f @ m['w']+m['b']
    v,g = np.tanh(r[...,:H]),expit(r[...,H:])
    return h+g*(v-h),(f,v,g)


def forward(m,x):
    h = np.zeros((len(x)+1,x.shape[1],H))
    tape = []
    for t,obs in enumerate(x):
        h[t+1],item = step(m,h[t],obs)
        tape.append(item)
    return h,tape


def objective(m,x,target):
    h,tape = forward(m,x)
    e = h[:-1] @ m['y']+m['d']-target
    n = len(x)*x.shape[1]
    error = .5*(e*e).sum()/n
    e /= n
    grad = dict(y=h[:-1].reshape(-1,H).T @ e.reshape(-1,4),d=e.sum((0,1)))
    local = e @ m['y'].T
    dh = np.zeros_like(h[0])
    dw,db = np.zeros_like(m['w']),np.zeros_like(m['b'])
    for t in reversed(range(len(x))):
        f,v,g = tape[t]
        dz = np.concatenate((dh*g*(1-v*v),dh*(v-h[t])*g*(1-g)),axis=1)
        dw += f.T @ dz
        db += dz.sum(0)
        dh = local[t]+dh*(1-g)+dz @ m['w'][9:].T
    return error,dict(w=dw,b=db,**grad)


def fit(k,mode):
    rng = np.random.default_rng([7600,k])
    m = init(rng)
    u,v = [{a:np.zeros_like(z) for a,z in m.items()} for _ in range(2)]
    trace = []
    for i in range(1,STEPS+1):
        x,reward,_,_ = sample(rng,B)
        val,grad = objective(m,x,reward)
        trace.append(val)
        for key,z in grad.items():
            u[key] = .9*u[key]+.1*z
            v[key] = .999*v[key]+.001*z*z
            m[key] -= .006*(u[key]/(1-.9**i))/(np.sqrt(v[key]/(1-.999**i))+1.e-8)
    # Linear ridge readout on separate exploratory histories, never fed to the policy.
    x,_,states,_ = sample(np.random.default_rng([7601,k]),512)
    h = forward(m,x)[0][:-1].reshape(-1,H)
    features = np.column_stack((h,np.ones(len(h))))
    decoder = np.linalg.solve(features.T @ features+np.eye(H+1),features.T @ states.reshape(-1,2))
    seal(f'fit_{k}',dict(**m,trace=np.array(trace),decoder=decoder),
         dict(run=k,steps=STEPS,batch=B,hidden=H),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    for k in RUNS:
        fit(k,mode)
