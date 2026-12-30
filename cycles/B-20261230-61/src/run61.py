"""Training only. All earlier action tokens come from the stochastic actor."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import csv,sys
ROOT = Path(__file__).resolve().parents[1]
B60 = ROOT.parent/'B-20261230-60'
sys.path.insert(0,str(B60/'src'))
from run60 import read,save,same,test,filehash
from score58 import fault
import memory61 as net

STORE = ROOT/'artifacts'
SPLIT = {int(r['seed']):r['split'] for r in csv.DictReader((ROOT/'audit/cohort.csv').open())}
TRAIN = [k for k in SPLIT if SPLIT[k]=='train']
HOLD = [k for k in SPLIT if SPLIT[k]=='test']


def seal(name,meta,d,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,d)
    h,r = read(path)
    assert h==meta
    same(d,r)
    print(name,len(d),filehash(path),flush=True)


def bank(seed):
    path = B60/'artifacts'/f"{'train' if seed in TRAIN else 'plan'}_{seed}.zip"
    _,d = read(path)
    tests = []
    for z in d['weights']:
        m, = fault(z)
        j = next(i for i in range(m) if test(z,m,i)[0]>0)
        tests.append((m,j))
    tests = np.array(tests,dtype='i2')
    pairs = np.argwhere(tests[:,0,None]!=tests[None,:,0]).astype('i2')
    assert (len(pairs)==0)==(SPLIT[seed]=='excluded')
    return dict(seed=seed,parent=filehash(path),tests=tests,pairs=pairs,ids=d['ids'],weights=d['weights'])


def sources(rng,banks,seeds):
    pairs = np.empty((len(seeds),2),dtype='i2')
    for s,b in banks.items():
        here = seeds==s
        if here.any():
            pairs[here] = b['pairs'][rng.integers(len(b['pairs']),size=here.sum())]
    return pairs


def execute(slots,commands,query):
    state = np.zeros((len(query),3),dtype='i1')
    row = np.arange(len(query))
    for address,command in zip(slots.T,commands.T):
        old = state[row,address]
        state[row,address] = np.where(command<2,command,1-old)
    return state[row,query]


def measure(banks,seeds,pairs,active,actions):
    codes,responses = [],[]
    cache = {}
    for seed,objects,idx,arm in zip(seeds,pairs,active,actions):
        key = seed,objects[idx],objects[arm]
        if key not in cache:
            b = banks[seed]
            cache[key] = test(b['weights'][objects[idx]],*b['tests'][objects[arm]])
        code,y = cache[key]
        codes.append(code)
        responses.append(y)
    return np.array(codes,dtype='i1'),np.stack(responses)


def stream(rng,n,length,actor):
    slots = rng.integers(3,size=(n,length),dtype='i1')
    offers = rng.integers(0,256,size=(n,length,3),dtype='u1')
    query = rng.integers(3,size=n,dtype='i1')
    commands = np.empty_like(slots)
    for start in range(0,n,512):
        ix = slice(start,start+512)
        p = net.probabilities(offers[ix]/255.,actor)
        commands[ix] = net.sample(p,rng.random(p.shape[:-1]))
    return slots,offers,commands,query


def experience(n,seed,banks,models,gate):
    rng = np.random.default_rng(seed)
    seeds = rng.choice(TRAIN,size=n)
    pairs = sources(rng,banks,seeds)
    slots,offers,commands,query = stream(rng,n,12,models['actor'])
    active = execute(slots,commands,query)
    obs = net.observation(query,np.where(rng.random(n)<.5,2,active))
    draw = rng.integers(2,size=n,dtype='i1')
    if gate:
        _,actions = net.act(obs,slots,commands,draw.astype(bool),models)
    else:
        actions = draw
    codes,signals = measure(banks,seeds,pairs,active,actions)
    data = dict(seeds=seeds,pairs=pairs,slots=slots,offers=offers,commands=commands,query=query,
                obs=obs,draw=draw,actions=actions,code=codes,responses=signals)
    return data


def run(mode):
    with ProcessPoolExecutor(5) as pool:
        banks = {b['seed']:b for b in pool.map(bank,TRAIN)}
    parents = {str(s):b['parent'] for s,b in banks.items()}
    rng = np.random.default_rng(610)
    offers = rng.random((8192,3))
    pick = rng.integers(3,size=len(offers))
    paid = rng.random(len(offers))<offers[np.arange(len(offers)),pick]
    models = dict(actor=net.estimator(offers,pick,paid,3,610))
    seal('offers',dict(seed=610),dict(offers=offers,pick=pick,paid=paid),mode)
    d = experience(32768,611,banks,models,False)
    for i in range(8):
        sl = slice(i*4096,(i+1)*4096)
        seal(f'train_{i}',dict(parents=parents,offset=sl.start),{k:v[sl] for k,v in d.items()},mode)
    y = (d['code']>0).astype(float)
    models['now'] = net.estimator(d['obs'],d['actions'],y,2,612)
    models['reader'] = net.train(d['slots'],d['commands'],d['query'],d['actions'],y)
    g = experience(16384,613,banks,models,True)
    for i in range(4):
        sl = slice(i*4096,(i+1)*4096)
        seal(f'gate_{i}',dict(parents=parents,offset=sl.start),{k:v[sl] for k,v in g.items()},mode)
    models['gate'] = net.estimator(g['obs'],g['draw'],g['code']>0,2,615)
    seal('models',dict(training=TRAIN),{name+'_'+k:v for name,w in models.items() for k,v in w.items()},mode)


def load_models():
    meta,d = read(STORE/'models.zip')
    assert meta['training']==TRAIN
    return {tag:{k[len(tag)+1:]:v for k,v in d.items() if k.startswith(tag+'_')}
            for tag in ('actor','reader','now','gate')}


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    run(sys.argv[1])
