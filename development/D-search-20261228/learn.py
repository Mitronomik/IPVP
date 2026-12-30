from world import *
import platform,sys,json
# Tuple counts: R yes, R no, L yes, L no. State indices ordered by total depth.
states=np.array([(a,b,c,t-a-b-c) for t in range(17) for a in range(t+1)
                  for b in range(t-a+1) for c in range(t-a-b+1)],dtype=int)
depth=states.sum(1)
idx=np.full((17,)*4,-1,dtype=int)
idx[tuple(states.T)]=np.arange(len(states))
child=idx[tuple((states[depth<16,None,:]+np.eye(4,dtype=int)[None]).transpose(2,0,1))]
X=states/16.
def aggregates():
    d=merge([load(f'train_outcome_{i}') for i in range(8)])
    obs=d['obs']
    # Last R and L, reserved as independent targets, never used in a prefix.
    target=np.column_stack([obs[:,:,16],d['base'],d['wide']])
    count=np.zeros(len(states))
    total=np.zeros((len(states),4))
    hist=np.pad(obs[:,:,:16].cumsum(2),((0,0),(0,0),(1,0)))
    for i in range(17):
        for j in range(17-i):
            a,c=hist[:,0,i],hist[:,1,j]
            v=idx[a,i-a,c,j-c]
            assert (v>=0).all()
            count+=np.bincount(v,minlength=len(states))
            for k in range(4):total[:,k]+=np.bincount(v,weights=target[:,k],minlength=len(states))
    assert count.sum()==153*32768
    avg=total/np.maximum(count[:,None],1)
    save('training_counts',counts=count,targets=avg,states=states)
    return count/count.sum(),avg
def init(seed):
    g=np.random.default_rng(seed)
    par=[]
    for a,b in [(4,48),(48,48),(48,4)]:
        s=(6/(a+b))**.5
        par.extend([g.uniform(-s,s,(a,b)),np.zeros(b)])
    return par
def forward(x,w):
    a=np.tanh(x@w[0]+w[1])
    b=np.tanh(a@w[2]+w[3])
    return 1/(1+np.exp(-(b@w[4]+w[5]))),a,b
def gradient(x,w,weights,t):
    y,a,b=forward(x,w)
    e=y-t
    f=weights[:,None]
    dz=2*f*e*y*(1-y)
    db=(dz@w[4].T)*(1-b*b)
    da=(db@w[2].T)*(1-a*a)
    return (f*e**2).sum(0),[x.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0)]
def train(seed,weights,t):
    w=init(seed)
    initial=[v.copy() for v in w]
    m=[np.zeros_like(v) for v in w];v=[np.zeros_like(z) for z in w]
    logs=[]
    for i in range(1,1801):
        loss,dw=gradient(X,w,weights,t)
        logs.append(loss)
        for j,d in enumerate(dw):
            m[j]=.9*m[j]+.1*d
            v[j]=.999*v[j]+.001*d*d
            w[j]-=.005*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1e-8)
    pred=forward(X,w)[0]
    assert np.isfinite(pred).all()
    save(f'net_{seed}',forecast=pred,curve=logs,**{f'initial{i}':p for i,p in enumerate(initial)},**{f'w{i}':p for i,p in enumerate(w)})
    print(seed,logs[-1],flush=True)
if __name__=='__main__':
    RAW.mkdir(exist_ok=True)
    if list(RAW.iterdir()):raise RuntimeError('use empty raw folder')
    (RAW/'runtime.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,machine=platform.machine(),system=platform.system())))
    generate(True)
    weights,t=aggregates()
    for seed in SEEDS:train(seed,weights,t)
