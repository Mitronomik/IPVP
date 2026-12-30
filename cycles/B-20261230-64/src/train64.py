"""Training, validation-only size selection and complete candidate archives."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import compose as nn
ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent/'B-20261230-63'
sys.path.insert(0,str(PARENT/'src'))
from train63 import (TRAIN,HOLD,BIND,OP,MODE,WIDE,SLOT,READER,read,save,same,
                     filehash,natural,net,load_models,bank,sources,measure,world)
STORE = ROOT/'artifacts'
RUNS = list(range(640,645))
SIZES = [2,3,4,5,8]
LENGTHS = [1,2,4,8]


def seal(name,d,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,d)
    h,r = read(path)
    assert h==meta
    same(d,r)
    return f'{name} {len(r)} {filehash(path)}'


def state(e,start):
    # Prefix of three single-cell loads implements the common initial condition.
    prefix = (6*np.arange(3)+start[:,None]).astype('i1')
    return world(np.column_stack((prefix,e)))


def sample(t,rng,actor,banks):
    n = 4096
    e,q = natural(rng,n,t,actor)
    start,a = rng.integers(2,size=(2,n),dtype='i1')
    ids = rng.choice(TRAIN,size=n)
    pairs = sources(rng,banks,ids)
    code,_ = measure(banks,ids,pairs,state(e,start)[np.arange(n),q],a)
    return dict(e=e,q=q,start=start,a=a,ids=ids,pairs=pairs,code=code)


def examples(d):
    x = np.where(BIND[d['e'],d['q'][:,None]],OP[d['e']],3).astype('i1')
    return x,d['start'],d['a'],(d['code']>0).astype(float)


def validation(w,check):
    h = nn.hard(w)
    x,start,a,y = check
    chosen = h[2][nn.tree(h,x),start]
    return int(((chosen==a)==y).sum())


def key(k,r):
    return f'k{k}_r{r}_'


def train(arg):
    seed,mode = arg
    banks = {s:bank(s) for s in TRAIN}
    actor = load_models()['actor']
    rng = np.random.default_rng(seed)
    meta = dict(seed=seed,actor=filehash(PARENT.parent/'B-20261230-61/artifacts/models.zip'),
              binding=filehash(PARENT.parent/'B-20261230-62/artifacts/model_620.zip'),
              banks={str(k):b['parent'] for k,b in banks.items()})
    batches = {t:sample(t,rng,actor,banks) for t in LENGTHS+[16]}
    log = [seal(f'learn_{seed}',{f't{t}_{k}':v for t,b in batches.items() for k,v in b.items()},meta,mode)]
    train_rows = [examples(batches[t]) for t in LENGTHS]
    check = examples(batches[16])
    data,results = {},[]
    for k in SIZES:
        for r in range(3):
            w = nn.fit(train_rows,k,[seed,k,r])
            results.append((k,r,validation(w,check)))
            data.update({key(k,r)+name:value for name,value in w.items()})
    best = max(results,key=lambda v:v[2])
    k,r,_ = best
    shuffled = [(x,s,a,rng.permutation(y)) for x,s,a,y in train_rows]
    ctrl = nn.fit(shuffled,k,[seed,k,r])
    data.update({'sham_'+name:value for name,value in ctrl.items()})
    data.update(results=np.array(results),best=np.array(best),sham_score=np.array([validation(ctrl,check)]))
    log.append(seal(f'model_{seed}',data,meta,mode))
    return '\n'.join(log)


def load(seed,sham=False):
    _,d = read(STORE/f'model_{seed}.zip')
    k,r,_ = d['best']
    tag = 'sham_' if sham else key(k,r)
    return nn.hard({name:d[tag+name] for name in ['input','join','head']})


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    with ProcessPoolExecutor(5) as pool:
        for report in pool.map(train,[(k,sys.argv[1]) for k in RUNS]):
            print(report,flush=True)
