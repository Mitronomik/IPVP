"""One randomized deletion per training episode with a single terminal trial."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent/'B-20261230-62'
sys.path.insert(0,str(PARENT/'src'))
from train62 import (load,sel,net,TRAIN,HOLD,bank,read,save,same,filehash,load_models,
                     stream,measure,sources)
STORE = ROOT/'artifacts'
RUNS = list(range(630,635))
READER = load(620)[0]
EVENT = np.arange(36,dtype='i1')
MODE,SLOT,WIDE,OP = np.unravel_index(EVENT,(2,3,2,3))


def encode(m,s,b,c):
    return (((m[:,None]*3+s)*2+b)*3+c).astype('i1')


def binding():
    # The pre-existing neural reader recognizes the recipients of each raw address.
    table = []
    for j in range(3):
        q = np.full(36,j)
        hits = [sel.mask(READER,((SLOT+k)%3)[:,None],OP[:,None],q,MODE)[:,0]
                for k in (0,1)]
        table.append(hits[0]|((WIDE==1)&hits[1]))
    return np.stack(table,axis=1)


BIND = binding()


def natural(rng,n,t,actor,balanced=False):
    s,_,c,q = stream(rng,n,t,actor)
    m = (rng.permutation(n)%2).astype('i1') if balanced else rng.integers(2,size=n,dtype='i1')
    b = rng.integers(2,size=s.shape,dtype='i1')
    return encode(m,s,b,c),q


def world(e):
    state = np.zeros((len(e),3),dtype='i1')
    idx = np.arange(len(e))
    for k in e.T:
        addr = (SLOT[k]+MODE[k]*(OP[k]==2))%3
        for offset in range(2):
            rows = idx[WIDE[k]>=offset]
            dst = (addr[rows]+offset)%3
            cmd = OP[k[rows]]
            state[rows,dst] = np.where(cmd==2,1-state[rows,dst],cmd)
    return state


def feature(k,j):
    return np.column_stack([np.eye(n)[a] for n,a in
            [(3,j),(2,MODE[k]),(3,SLOT[k]),(2,WIDE[k]),(3,OP[k])]])


def seal(name,d,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,d)
    h,r = read(path)
    assert h==meta
    same(d,r)
    return f'{name} {len(r)} {filehash(path)}'


def train(job):
    seed,mode = job
    rng = np.random.default_rng(seed)
    n = 32768
    banks = {k:bank(k) for k in TRAIN}
    actor = load_models()['actor']
    e,q = natural(rng,n,12,actor)
    t = rng.integers(8,12,size=n,dtype='i1')
    erase = rng.integers(2,size=n,dtype='i1')
    i = np.arange(n)
    keep = BIND[e,q[:,None]] & ((erase[:,None]==0)|(np.arange(12)>=t[:,None]))
    choice = sel.act(READER,OP[e],keep)
    ids = rng.choice(TRAIN,size=n)
    pairs = sources(rng,banks,ids)
    code,_ = measure(banks,ids,pairs,world(e)[i,q],choice)
    rows = dict(e=e,q=q,t=t,erase=erase,choice=choice,ids=ids,pairs=pairs,code=code)
    meta = dict(seed=seed,reader=filehash(PARENT/'artifacts/model_620.zip'),
                actor=filehash(PARENT.parent/'B-20261230-61/artifacts/models.zip'),
                banks={str(k):b['parent'] for k,b in banks.items()})
    logs = []
    for j in range(2):
        section = slice(j*16384,(j+1)*16384)
        logs.append(seal(f'learn_{seed}_{j}',{k:v[section] for k,v in rows.items()},meta,mode))
    x = feature(e[i,t],q)
    y = code>0
    data = {}
    grid = feature(np.repeat(EVENT,3),np.tile(np.arange(3),36))
    for tag,target in [('main',y),('sham',rng.permutation(y))]:
        model = net.estimator(x,erase,target,2,seed+100)
        data.update({tag+'_'+k:v for k,v in model.items()})
        data[tag] = net.value(grid,2,model).reshape(36,3,2)
    logs.append(seal(f'model_{seed}',data,meta,mode))
    return '\n'.join(logs)


def policy(run):
    _,d = read(STORE/f'model_{run}.zip')
    gap = d['main'][:,:,0]-d['main'][:,:,1]
    return dict(agent=gap<=.05,zero=gap<=0,sham=d['sham'][:,:,0]-d['sham'][:,:,1]<=.05)


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    with ProcessPoolExecutor(5) as pool:
        for report in pool.map(train,[(k,sys.argv[1]) for k in RUNS]):
            print(report,flush=True)
