"""Collect observed streams and counterfactual tapes. No analytic teacher."""
import csv,sys,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import agent43 as agent
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT.parent/p/'src') for p in ['B-20261228-21','B-20261228-15']]
from neural import Adam
from apparatus import read,save,same
COHORT=list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
SIZES=[4,8,16,32,64,128,256]
UNSEEN=[12,48,192]
PRICES=[.015,.075]
RESERVES=[.55,.65,.75,.85,.95]
BATCH,STEPS=256,5000
NAMES=['full','blind']

def train(seed):
    rng=np.random.default_rng([seed,430])
    init=[agent.initialize(rng,d,1) for d in [2,6]]
    nets=[[{k:v.copy() for k,v in net.items()} for net in init] for _ in NAMES]
    opts=[[Adam(),Adam()] for _ in NAMES]
    curves=[]
    digest=hashlib.sha256()
    for t in range(STEPS):
        n=rng.choice(SIZES,BATCH)
        p=rng.beta(3,1,BATCH)
        k=rng.binomial(n,p)
        b=rng.uniform(.50,.95,BATCH)
        cost=rng.uniform(0,.09,BATCH)
        probe_bits=rng.binomial(24,p)
        final=rng.binomial(64,p)/64.
        explore=rng.random(BATCH)<(.85-.48*t/STEPS)
        lr=.0035*(1-.96*t/STEPS)
        log=[]
        for i in range(2):
            stats,ask,use=agent.update(nets[i],opts[i],k,n,b,cost,
                lambda mask:probe_bits[mask],lambda:final,explore,lr,bool(i))
            log.append(stats)
            digest.update(np.column_stack([ask,use,np.where(ask,probe_bits,-1),64*final]).astype('int8').tobytes())
        curves.append(log)
    arrays={name+'_'+part+'_'+k:v for name,pair in zip(NAMES,nets)
            for part,net in zip(['estimate','query'],pair) for k,v in net.items()}
    return nets,dict(**arrays,curve=np.asarray(curves,dtype='float32'),
                     signature=np.frombuffer(digest.digest(),dtype='uint8'))

def restore(d,name):
    def get(tag):
        return {k[len(tag):]:v for k,v in d.items() if k.startswith(tag)}
    return get(name+'_estimate_'),get(name+'_query_')

def random_panel(seed,tag,N,sizes):
    rng=np.random.default_rng([seed,tag])
    n=rng.choice(sizes,N)
    p=rng.beta(3,1,N)
    return dict(n=n.astype('int16'),p=p,k=rng.binomial(n,p).astype('int16'),
                b=rng.choice(RESERVES,N),extra=rng.binomial(24,p).astype('int8'),
                final=rng.binomial(64,p).astype('int8'))

def matched_panel(seed):
    rng=np.random.default_rng([seed,433])
    n=np.repeat([4,256],1024)
    k=3*n//4
    p=rng.beta(k+3,n-k+1)
    return dict(n=n.astype('int16'),p=p,k=k.astype('int16'),
                b=np.full(len(n),.75),extra=rng.binomial(24,p).astype('int8'),
                final=rng.binomial(64,p).astype('int8'))

def trial(pair,blind,k,n,b,c,probe):
    model,policy=pair
    before=agent.estimate(model,k,n,blind)
    gain,_=agent.query(policy,k,n,b,c,before,blind)
    ask=gain>0
    after=before.copy()
    after[ask]=agent.estimate(model,k[ask]+probe(ask),n[ask]+24,blind)
    return np.column_stack([before,gain,ask,after,after>=b]).astype('float32')

def simulate(seed,nets):
    tapes={'main':random_panel(seed,431,4096,SIZES),
           'transfer':random_panel(seed,432,2048,UNSEEN),
           'matched':matched_panel(seed)}
    arrays={}
    for tag,d in tapes.items():
        arrays.update({tag+'_'+k:v for k,v in d.items()})
        reserves=[d['b']] if tag!='matched' else [np.full(len(d['n']),v) for v in [.75,.55,.95]]
        for i,name in enumerate(NAMES):
            rec=np.stack([[trial(nets[i],bool(i),d['k'],d['n'],b,np.full(len(b),price),
                             lambda mask:d['extra'][mask]) for price in PRICES] for b in reserves])
            arrays[tag+'_'+name]=rec
    return arrays

def run(args):
    row,mode=args
    seed=int(row['seed'])
    path=ROOT/f'artifacts/experience_{seed}.zip'
    meta=dict(row=row,prices=PRICES,policies=NAMES,matched_b=[.75,.55,.95],
              columns=['before','gain','ask','after','use'])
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
        for report in pool.map(run,[(row,mode) for row in COHORT]):
            print(report,flush=True)
