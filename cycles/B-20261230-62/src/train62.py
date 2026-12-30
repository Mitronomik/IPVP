"""Training only. Reuse single-trial history from B61 and log new randomized routes."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import selector as sel
ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent/'B-20261230-61'
sys.path.insert(0,str(PARENT/'src'))
from run61 import (STORE as OLD,TRAIN,HOLD,net,load_models,stream,bank,read,save,
                   filehash,same,sources,execute,measure)
from decide61 import matched
STORE = ROOT/'artifacts'
RUNS = list(range(620,625))


def seal(name,arrays,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,arrays)
    h,d = read(path)
    assert h==meta
    same(d,arrays)
    return f'{name} {len(d)} {filehash(path)}'


def raw(e,c,m):
    return ((e-m[:,None]*(c==2))%3).astype('i1')


def effective(s,c,m):
    return ((s+m[:,None]*(c==2))%3).astype('i1')


def reuse():
    fields = ['slots','commands','query','actions','code']
    data = [read(OLD/f'train_{i}.zip')[1] for i in range(8)]
    e,c,q,a,y = [np.concatenate([d[k] for d in data]) for k in fields]
    m = np.random.default_rng(625).integers(2,size=len(e),dtype='i1')
    s = raw(e,c,m)
    assert np.array_equal(e,effective(s,c,m))
    return s,c,q,m,a,(y>0).astype(float)


def choose(x,model):
    return net.value(x,2,model)


def practice(rng,n,t,models,w,banks):
    e,offers,c,q = stream(rng,n,t,models['actor'])
    m = rng.integers(2,size=n,dtype='i1')
    block = rng.integers(3,size=n,dtype='i1')
    other = (q[:,None]+1+rng.integers(2,size=e.shape))%3
    j = np.arange(t)
    noise = ((block[:,None]==1)&(j>=9))|((block[:,None]==2)&(j<t-9))
    e[noise] = other[noise]
    s = raw(e,c,m)
    ids = rng.choice(TRAIN,size=n)
    pairs = sources(rng,banks,ids)
    draw = rng.integers(2,size=n,dtype='i1')
    small = draw==1
    a = np.empty(n,dtype='i1')
    a[~small] = net.remember(s[~small],c[~small],q[~small],models['reader']).argmax(1)
    a[small] = sel.act(w,c[small],sel.mask(w,s[small],c[small],q[small],m[small]))
    active = execute(effective(s,c,m),c,q)
    code,_ = measure(banks,ids,pairs,active,a)
    return dict(s=s,c=c,q=q,m=m,block=block,ids=ids,pairs=pairs,draw=draw,a=a,code=code)


def run(job):
    seed,mode = job
    w = sel.train(reuse(),seed)
    rng = np.random.default_rng([seed,626])
    banks = {key:bank(key) for key in TRAIN}
    meta = dict(run=seed,models=filehash(OLD/'models.zip'),banks={str(k):b['parent'] for k,b in banks.items()},
                inputs=[filehash(OLD/f'train_{i}.zip') for i in range(8)])
    models = load_models()
    rows,logs = [],[]
    for t,n in [(12,5462),(32,5461),(64,5461)]:
        d = practice(rng,n,t,models,w,banks)
        logs.append(seal(f'practice_{seed}_{t}',d,meta,mode))
        rows.append((sel.features(d['s'],d['q'],d['m']),d['draw'],d['code']>0))
    x,a,y = map(np.concatenate,zip(*rows))
    route = net.estimator(x,a,y,2,seed+100)
    perm = net.estimator(x,a,rng.permutation(y),2,seed+100)
    arrays = {tag+'_'+k:v for tag,r in [('sel',w),('route',route),('perm',perm)] for k,v in r.items()}
    logs.append(seal(f'model_{seed}',arrays,meta,mode))
    return '\n'.join(logs)


def load(seed):
    h,d = read(STORE/f'model_{seed}.zip')
    assert h['run']==seed and h['models']==filehash(OLD/'models.zip')
    return [{k[len(tag)+1:]:v for k,v in d.items() if k.startswith(tag+'_')}
            for tag in ('sel','route','perm')]


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    with ProcessPoolExecutor(5) as pool:
        for report in pool.map(run,[(k,sys.argv[1]) for k in RUNS]):
            print(report,flush=True)
