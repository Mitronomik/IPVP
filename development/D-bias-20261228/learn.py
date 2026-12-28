"""Logged Bernoulli outcomes. A method's unobserved result is never a loss target."""
from common import *
import platform,json
def samples(g):
    shape=(3000,512)
    n=g.integers(47,size=shape)
    b=g.binomial(n,g.choice([0,.15,.5,.85,1.],size=shape))
    u,v=g.choice([.1,.5],size=(2,)+shape)
    x=g.binomial(b,u)
    y=g.binomial(n-b,v)
    action=g.integers(2,size=shape)
    err=g.random(shape)<np.where(action==0,u,v)
    return np.stack([b-x,x,n-b-y,y,action,err,u==.1,v==.1],axis=2).astype('u1')
def init(seed):
    g=np.random.default_rng(seed)
    w=[]
    for a,b in [(4,32),(32,32),(32,2)]:
        radius=np.sqrt(6/(a+b))
        w.extend([g.uniform(-radius,radius,(a,b)),np.zeros(b)])
    return w
def apply(counts,w):
    x=np.log1p(counts.astype('f8'))/3
    a=np.tanh(x@w[0]+w[1])
    b=np.tanh(a@w[2]+w[3])
    return b@w[4]+w[5],b,a,x
def grad(data,w):
    logits,b,a,x=apply(data[:,:4],w)
    rows=np.arange(len(x))
    j=data[:,4];y=data[:,5]
    chosen=logits[rows,j]
    loss=np.logaddexp(0.,chosen*(1.-2.*y)).mean()
    q=np.zeros_like(logits)
    q[rows,j]=(model.sig(chosen)-y)/len(x)
    db=(q@w[4].T)*(1-b*b)
    da=(db@w[2].T)*(1-a*a)
    return loss,[x.T@da,da.sum(0),a.T@db,db.sum(0),b.T@q,q.sum(0)]
def train():
    assert not list(RAW.iterdir())
    (RAW/'runtime.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,machine=platform.machine(),
                system=platform.system(),base_commit='486a31b6578c48b4727341a84e5578ede7411f72',inputs=BIND),indent=2))
    data=samples(np.random.default_rng(283001))
    for k,batch in enumerate(np.split(data,10)):save(f'log_{k}',data=batch)
    for s in SEEDS:
        w=init(s)
        initial=[v.copy() for v in w]
        # Shared Adam uses 0.006. Implement the fixed 0.003 rate directly here.
        m=[np.zeros_like(p) for p in w];v=[p.copy() for p in m]
        curve=[]
        for i,row in enumerate(data,1):
            loss,ds=grad(row[:,:6],w)
            curve.append(loss)
            for j,d in enumerate(ds):
                m[j]=.9*m[j]+.1*d
                v[j]=.999*v[j]+.001*d*d
                w[j]-=.003*(m[j]/(1.-.9**i))/(np.sqrt(v[j]/(1.-.999**i))+1.e-8)
        assert np.isfinite(curve).all()
        print(s,len(curve),np.mean(curve[:100]),np.mean(curve[-100:]),flush=True)
        save(f'mlp_{s}',curve=curve,**{f'initial{i}':z for i,z in enumerate(initial)},**{f'w{i}':z for i,z in enumerate(w)})
if __name__=='__main__':train()
