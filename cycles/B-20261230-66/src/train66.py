"""Two fitted value models. The simulator owns the original record and the audit log."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261230-65'/'src'))
from train65 import (TRAIN,HOLD,OLD,STORE as B65,net,read,save,same,record,sub,
                     filehash,environment_target,load_models,get_codec,bank,sources,measure)
from decide65 import targeted
from runtime65 import Revised

STORE = ROOT/'artifacts'
RUNS = range(660,665)
PRICE = .12
N = 16384


def seal(name,data,meta,mode):
    path = STORE/(name+'.zip')
    if mode=='fit':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    print(name,len(r),filehash(path),flush=True)


def panel(rng,good):
    # Past verified A/B questions, independent of the current pair.
    n = len(good)
    key = rng.integers(2,size=(n,1,12),dtype='i1')
    guesses = rng.integers(2,size=(n,3,12),dtype='i1')
    past = np.where(good[:,:,None],key,guesses)
    return dict(key=np.packbits(key,axis=2),past=np.packbits(past,axis=2))


def rates(d,k=12):
    return np.unpackbits(d['key']^d['past'],axis=2,count=k).mean(2)*(-2)+1


def damage(rng,aux,state):
    # Select one legal auxiliary byte per pair and channel on failure.
    n = len(state)
    good = state[:,None]==np.arange(3)
    ix = 2*np.arange(n)[:,None]+rng.integers(2,size=(n,3))
    tapes = np.where(good.repeat(2,0),aux.reshape(-1,1),aux.reshape(-1)[ix].repeat(2,0))
    gaps = rng.random((n,3))<.2
    gaps[:,0] = False
    return dict(tapes=tapes,gaps=gaps.repeat(2,0),
                **{k:v.repeat(2,0) for k,v in panel(rng,good).items()})


def decode(m,old,aux,q,s):
    return np.array([m.query(bytes((int(a),int(b))),int(j),int(t))
                     for a,b,j,t in zip(old.ravel(),aux.ravel(),q,s)],dtype='i1')


def channels(m,old,d,q,s):
    bits = np.stack([decode(m,old,v,q,s) for v in d['tapes'].T],axis=1)
    return np.where(d['gaps'],-1,bits)


def before(local,history):
    return np.column_stack((2*local-1,history))


def after(x,route,reply):
    return np.column_stack((x,np.eye(3)[route],reply==0,reply==1))


def choose(x,route,reply,model,forced=False):
    prob = net.value(after(x,route,reply),2,model)
    gain = 4*prob-3
    if not forced:
        gain = np.column_stack((gain,np.zeros(len(route))))
    return gain.argmax(1).astype('i1'),prob


def plan(x,model):
    values = 4*net.value(x,3,model)-3
    values[:,1:] -= PRICE
    return values.argmax(1).astype('i1'),values


def sample(seed,stage,actor,banks,codec,terminal=None):
    rng = np.random.default_rng([seed,66,stage])
    events,prompts = zip(*(targeted(rng,actor,'first') for _ in range(N//256)))
    e,q = np.concatenate(events),np.concatenate(prompts)
    s = rng.integers(2,size=N,dtype='i1').repeat(2)
    old,aux = OLD.stream(e),codec.stream(e)
    assert np.array_equal(old[::2],old[1::2])
    state = rng.integers(4,size=N,dtype='i1')
    env = damage(rng,aux,state)
    # One randomly selected twin per independent training question.
    ix = 2*np.arange(N)+rng.integers(2,size=N)
    d = {k:v[ix] for k,v in env.items()}
    y = environment_target('first',e[ix],q[ix],s[ix],None)
    ids = rng.choice(np.array(TRAIN,dtype='i4'),size=N)
    pairs = sources(rng,banks,ids)
    bits = channels(Revised(650,'first'),old[ix],d,q[ix],s[ix])
    route = rng.integers(3,size=N,dtype='i1')
    reply = bits[np.arange(N),route]
    x = before(bits[:,0],rates(d))
    if terminal is None:
        a = rng.integers(2,size=N,dtype='i1')
    else:
        a,_ = choose(x,route,reply,terminal)
    used = a!=2
    code = np.full(N,-1,dtype='i1')
    code[used],_ = measure(banks,ids[used],pairs[used],y[used],a[used])
    d.update(ids=ids,pairs=pairs,route=route,reply=reply,a=a,code=code,
             local=bits[:,0],original=aux[ix],old=old[ix],q=q[ix],s=s[ix],state=state)
    return d


def train(seed,actor,banks,codec,mode):
    out = {}
    a = sample(seed,0,actor,banks,codec)
    record(out,'trial',a)
    x = before(a['local'],rates(a))
    terminal = net.estimator(after(x,a['route'],a['reply']),a['a'],a['code']>0,2,seed)
    record(out,'terminal',terminal)
    b = sample(seed,1,actor,banks,codec,terminal)
    record(out,'choice',b)
    score = np.where(b['a']==2,.75,b['code']>0)
    planner = net.estimator(before(b['local'],rates(b)),b['route'],score,3,seed+100)
    record(out,'planner',planner)
    meta = dict(seed=seed,n=N,price=PRICE,law='first',parent=filehash(B65/'fit_650_first.zip'),
                banks={str(k):v['parent'] for k,v in banks.items()})
    seal(f'fit_{seed}',out,meta,mode)


if __name__=='__main__':
    mode, = sys.argv[1:]
    assert mode in ('fit','replay')
    banks = {line:bank(line) for line in TRAIN}
    actor = load_models()['actor']
    codec = get_codec(read(B65/'fit_650_first.zip')[1])
    for seed in RUNS:
        train(seed,actor,banks,codec,mode)
