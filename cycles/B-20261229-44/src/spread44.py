"""Frozen transfer for variable numbers of original observations."""
from run44 import (ROOT,COHORT,read,save,same,np,sys,hashlib,acquire,restore,
                   offers,logs,scatter)
M=[4,8,16,32,64,96,192]
N=512
LAYOUTS=['original','mixed','sorted']

def posterior_sample(rng,m):
    vals=[]
    while sum(map(len,vals))<N:
        p=.15+.80*rng.beta(3,1,16384)
        vals.append(p[rng.binomial(m,p)==3*m//4])
    return np.concatenate(vals)[:N]

def generate(seed,nets):
    rng=np.random.default_rng([seed,442])
    slot=rng.integers(2,size=N,dtype='int8')
    h=logs(rng,slot)
    ordered=np.tile(np.array([48,48,48,0],dtype='int16'),(N,1))
    shuffled=scatter(rng,ordered)
    data=dict(slot=slot,hist=h,ordered=ordered,shuffled=shuffled)
    cases=[]
    b=np.full(N,.75)
    for m in M:
        p=posterior_sample(rng,m)
        position=rng.random((N,m)).argsort(1)
        g=((position<3*m//4).reshape(N,4,m//4).sum(2)*(192//m)).astype('int16')
        new=rng.binomial(24,p).astype('int8')
        old=rng.binomial(24,.75,N).astype('int8')
        future=rng.binomial(64,p).astype('int8')
        actions=np.stack([acquire(nets,v,h,b,.008,offers(slot,new,old)) for v in (g,shuffled,ordered)])
        cases.append(dict(p=p,groups=g,fresh=new,replay=old,final=future,actions=actions))
    for k in cases[0]:
        data[k]=np.stack([case[k] for case in cases])
    return data

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('collect','replay')
    for row in COHORT:
        seed=int(row['seed'])
        parent=ROOT/f'artifacts/dependence_{seed}.zip'
        _,weights=read(parent)
        path=ROOT/f'artifacts/spread_{seed}.zip'
        meta=dict(row=row,m=M,layouts=LAYOUTS,n=N,parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
        d=generate(seed,restore(weights))
        if mode=='collect':
            save(path,meta,d)
        header,saved=read(path)
        assert meta==header
        same(d,saved)
        print(f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}',flush=True)
