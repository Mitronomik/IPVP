"""B78. Each component of the old regime can recur independently."""
from pathlib import Path
import sys, io, json, zipfile
ROOT = Path(__file__).resolve().parents[1]
B77 = ROOT.parent/'B-20261230-77'
B76 = ROOT.parent/'B-20261230-76'
sys.path.insert(0,str(B76/'src'))
from train76 import (np,T,H,B,STEPS,RUNS,I,SIGN,SENSOR,sha,read,rates,potential,
                     observe,init,step,forward,objective)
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


def sample(rng,n):
    t = np.arange(T)[:,None]
    onset = rng.integers(10,23,n)
    turn = onset+rng.integers(12,25,n)
    initial = rng.integers(4,size=n)
    middle = rng.integers(4,size=n)
    mask = (rng.random(n)>=.75)*2+(rng.random(n)>=.75)
    final = initial^mask
    # Code of the optimal check is only used to generate the environment.
    regime = np.where(t<onset,initial,np.where(t<turn,middle,final))
    p,c = rates(regime<2,regime%2)
    env = potential(p,c,rng.random((3,T,n,4)))
    a = rng.integers(4,size=(T,n))
    x,_,_ = observe(*env,a)
    return x,(env[0]-env[1])/3,env,(initial,middle,final,onset,turn)


def fit(k,mode):
    m = init(np.random.default_rng([7600,k]))
    rng = np.random.default_rng([7800,k])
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
    seal(f'fit_{k}',dict(**m,trace=np.array(trace)),
         dict(run=k,steps=STEPS,batch=B,hidden=H,base=sha(B76/'src/train76.py'),
              previous=sha(B77/'artifacts'/f'fit_{k}.zip')),mode)


def tune(mode):
    env = sample(np.random.default_rng(7802),2048)[2]
    grid = []
    for a in (.03,.08,.15,.25,.40):
        for b in (.05,.12,.25,.45,.75):
            act = rule(env,a,b)
            loss = observe(*env,act)[1].sum(-1).mean()
            grid.append((a,b,loss))
    z = np.array(grid)
    seal('baseline',dict(scores=z,best=z[z[:,2].argmin(),:2]),
         dict(seed=7802,n=2048,base=sha(B76/'src/baseline76.py')),mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    for k in RUNS:
        fit(k,mode)
    tune(mode)
