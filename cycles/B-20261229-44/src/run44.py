"""Training and acquisition. See score44.py for separate post hoc readouts."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,sys,hashlib
import numpy as np
import agent44 as agent
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261229-43/src'))
from run43 import Adam,read,save,same
COHORT=list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
N,STEPS,BATCH=1024,5000,256
KINDS=['I','D','C']
PRICES=[.008,.08]

def archive(rng,kind):
    theta=rng.beta(3,1,len(kind))
    p=.15+.80*theta
    # 0 independent, 1 exact repetition, 2 shared latent session.
    q=np.where(kind[:,None]==2,np.where(rng.random((len(p),4))<theta[:,None],.95,.15),p[:,None])
    q=np.where(kind[:,None]==1,(rng.random(q.shape)<q).astype(float),q)
    return p,rng.binomial(48,q).astype('int16')

def logs(rng,slot):
    # Separate historical tasks. Conditional on the original control bit.
    match=np.where(slot[:,None]==np.arange(2),.5,.92)
    ones=rng.binomial(16,.5,size=match.shape)
    m1=rng.binomial(ones,match)
    m0=rng.binomial(16-ones,match)
    return np.stack([m0,16-ones-m0,ones-m1,m1],axis=2).astype('int8')

def offers(slot,fresh,reused):
    return np.where(slot[:,None]==np.arange(2),fresh[:,None],reused[:,None])

def train(seed):
    rng=np.random.default_rng([seed,440])
    nets=[agent.initialize(rng,12,2),agent.initialize(rng,15,1)]
    opts=[Adam(),Adam()]
    curve=[]
    digest=hashlib.sha256()
    for t in range(STEPS):
        p,groups=archive(rng,rng.integers(3,size=BATCH))
        slot=np.where(rng.random(BATCH)<.2,-1,rng.integers(2,size=BATCH))
        hist=logs(rng,slot)
        fresh=rng.binomial(24,p)
        old=rng.binomial(24,groups.sum(1)/192)
        potential=offers(slot,fresh,old)
        future=rng.binomial(32,p[:,None],size=(BATCH,2))
        seen=rng.random(BATCH)>=.20
        b=rng.uniform(.50,.95,BATCH)
        c=rng.uniform(0,.09,BATCH)
        explore=np.where(rng.random(BATCH)<(.85-.40*t/STEPS),rng.integers(1,3,BATCH),0)
        lr=.0035*(1-.96*t/STEPS)
        stats,act,use=agent.update(nets,opts,groups,seen,hist,b,c,explore,
                    lambda ix,j:potential[ix,j],lambda:future,lr)
        curve.append(stats)
        digest.update(np.column_stack([act,use,future]).astype('int8').tobytes())
    arrays={name+'_'+k:v for name,net in zip(('est','value'),nets) for k,v in net.items()}
    return nets,dict(**arrays,curve=np.asarray(curve,'float32'),signature=np.frombuffer(digest.digest(),'uint8'))

def restore(d):
    return [{k[len(tag):]:v for k,v in d.items() if k.startswith(tag)} for tag in ('est_','value_')]

def matched(rng,world):
    out=[]
    total=0
    while total<N:
        p,g=archive(rng,np.full(16384,world))
        take=g.sum(1)==144
        if world==2:
            take &= ((g>0)&(g<48)).any(1)
        out.append((p[take],g[take]))
        total+=int(take.sum())
    return tuple(np.concatenate(x)[:N] for x in zip(*out))

def scatter(rng,groups):
    # Randomly reassign individual binary rows, keeping the total fixed.
    remain=groups.sum(1)
    values=[]
    for i in range(3):
        v=rng.hypergeometric(remain,192-48*i-remain,48)
        remain=remain-v
        values.append(v)
    return np.column_stack(values+[remain]).astype('int16')

def acquire(nets,g,h,b,price,potential,visible=True):
    n=len(g)
    act,pre,risk,gain,x,_=agent.select(nets,g,np.full(n,visible),h,b,np.full(n,price))
    ix=np.flatnonzero(act)
    j=act[ix]-1
    received=np.full(n,-1,'int16')
    received[ix]=potential[ix,j]
    after=pre.copy()
    after[ix]=agent.estimate(nets[0],agent.input_row(x[ix],h[ix,j],received[ix]))[0]
    return np.column_stack([pre,risk,gain,act,received,after,after>=b]).astype('float32')

def simulate(seed,nets):
    rng=np.random.default_rng([seed,441])
    world=np.repeat(np.arange(3),N)
    slot=np.tile(rng.integers(2,size=N,dtype='int8'),3)
    h=np.tile(logs(rng,slot[:N]),(3,1,1))
    empty=np.full(3*N,-1)
    both=np.tile(logs(rng,empty[:N]),(3,1,1))
    result=dict(slot=slot,hist=h,both=both)
    for name in ('matched','ordinary'):
        if name=='matched':
            p,g=(np.concatenate(v) for v in zip(*(matched(rng,i) for i in range(3))))
            b=np.full(len(p),.75)
        else:
            p,g=archive(rng,world)
            b=rng.uniform(.50,.95,len(p))
        new=rng.binomial(24,p).astype('int8')
        old=rng.binomial(24,g.sum(1)/192).astype('int8')
        old2=rng.binomial(24,g.sum(1)/192).astype('int8')
        potential=offers(slot,new,old)
        final=rng.binomial(64,p).astype('int8')
        rec=dict(p=p,groups=g,reserve=b,fresh=new,replay=old,replay2=old2,final=final,
                 mixed=scatter(rng,g),cheap=acquire(nets,g,h,b,PRICES[0],potential),
                 dear=acquire(nets,g,h,b,PRICES[1],potential),
                 absent=acquire(nets,g,both,b,PRICES[0],np.column_stack([old,old2])),
                 hidden=acquire(nets,g,h,b,PRICES[0],potential,False))
        result.update({name+'_'+k:v for k,v in rec.items()})
    return result

def job(args):
    row,mode=args
    seed=int(row['seed'])
    path=ROOT/f'artifacts/dependence_{seed}.zip'
    meta=dict(row=row,order=KINDS,n=N,prices=PRICES,
              fields=['prior','risk','v1','v2','action','receipt','after','use'])
    nets,weights=train(seed)
    data=dict(**weights,**simulate(seed,nets))
    if mode=='fit':
        save(path,meta,data)
    h,d=read(path)
    assert h==meta
    same(data,d)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in COHORT]):
            print(report,flush=True)
