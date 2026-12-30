from core import *
import platform,sys,json
def generate(g,n):
    a=g.random(n)<.5
    flip=g.random((41,n))<.03;flip[0]=False
    best=a^(np.cumsum(flip,axis=0)%2==1)
    prob=np.where(best,6/7,1/7)
    audit=g.random(prob.shape)<prob
    sham=g.random(prob.shape)<.5
    y=g.random(prob.shape)<prob
    rates=g.choice([.06,.22,.50],size=n)
    used=g.random(prob.shape)<rates
    used[0]=False
    return (best+2*audit+4*sham+8*y+16*used).astype('u1'),rates
def inputs(code,coin):
    x=np.zeros(code.shape+(2,))
    x[0,:,0]=2.*(code[0]&1)-1
    obs=2.*((code>>(1+int(coin)))&1)-1
    x[:,:,1]=obs*((code&16)!=0)
    return x,(code>>3)&1,obs
def data():
    g=np.random.default_rng(282601)
    for k in range(3):
        code,rates=zip(*(generate(g,128) for _ in range(200)))
        save(f'train_{k}',code=code,rates=rates)
    g=np.random.default_rng(282602)
    for k in range(4):
        code,rates=generate(g,16384)
        save(f'transitions_{k}',code=code,rates=rates,length=g.integers(40,size=16384,dtype='u1'))
def states(w,coin):
    hs=[];nx=[];cost=[]
    for k in range(4):
        d=load(f'transitions_{k}')
        x,y,obs=inputs(d['code'],coin)
        l=d['length']
        h=np.zeros((len(l),D)); curr=h.copy()
        for t in range(40):
            h,_=cell(x[t],h,w)
            curr[l==t]=h[l==t]
        ix=(l+1,np.arange(len(l)))
        branches=np.stack((step(curr,0,w),step(curr,obs[ix],w)),1)
        p=head(branches.reshape(-1,D),w).reshape(-1,2)
        hs.append(curr);nx.append(branches)
        cost.append((p-y[ix][:,None])**2+[0,.10])
    return np.concatenate(hs),np.concatenate(nx),np.concatenate(cost)
def train(seed,coin):
    g=np.random.default_rng(seed)
    w=init(g)
    initial=[p.copy() for p in w]
    opt=Adam(w,.006)
    logs=[]
    for k in range(3):
        codes=load(f'train_{k}')['code']
        for c in codes:
            x,y,_=inputs(c,coin)
            val,d=loss(x,y,w)
            logs.append((val,opt.update(d,1.)))
        print(seed,coin,len(logs),np.mean(logs[-100:],axis=0),flush=True)
    H,X,cost=states(w,coin)
    q=initq(g);qinit=[p.copy() for p in q]
    optim=Adam(q,.003)
    records=[];history=[]
    for it in range(12):
        target=cost.copy()
        if it:target+=.9*values(X.reshape(-1,D),q).min(1).reshape(-1,2)
        for _ in range(5):
            for ix in g.permutation(len(H)).reshape(-1,512):
                val,d=qloss(H[ix],target[ix],q)
                records.append((val,optim.update(d)))
        history.append([p.copy() for p in q])
    print("actions fit",seed,coin,len(records),flush=True)
    save(f'weights_{seed}_{int(coin)}',log=logs,qlog=records,**mapping(initial,'initial'),**mapping(w,'final'),
         **mapping(qinit,'qinit'),**mapping([np.stack(z) for z in zip(*history)],'q'))
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    if list(ROOT.iterdir()):raise RuntimeError('use empty raw folder')
    (ROOT/'runtime.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,machine=platform.machine(),system=platform.system())))
    data()
    for coin in (False,True):
        for seed in SEEDS:train(seed,coin)
