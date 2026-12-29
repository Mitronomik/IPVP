"""Closed-loop B51 test environment with frozen B49 and B50A policies."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,sys,hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B50 = ROOT.parent/'B-20261229-50'
sys.path.insert(0,str(B50/'src'))
from run50 import ag,adapt,parent as prior,read,save,same,digest
import agent51 as ai

COHORT = list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
TRAIN,N = 2**18,1024
H = np.array([8,32,128,512])
MODES = ['paid','open','mixed','reverse','half','near']


def parent(seed):
    (rate,_),g,base = prior(seed)
    path = B50/f'A/artifacts/repair_{seed}.zip'
    meta,d = read(path)
    assert meta['base']==base and int(meta['row']['seed'])==seed
    j = int(d['selected_choice'][0])
    model = None if j<0 else {p:d[f'selected_{j}_{p}'] for p in 'ubvd'}
    x = ag.inputs([0,0,100],[0,100,100],True)
    x[0,0] = 1.
    p = np.stack([ag.forecast(rate,a) for a in [x,adapt.encode(model,x,j)]])
    actions = ag.apply(p,g).astype(int)
    return p,actions,g,[base,hashlib.sha256(path.read_bytes()).hexdigest()]


def archive(seed):
    rng = np.random.default_rng([seed,510])
    q = rng.random(TRAIN)
    old,new = rng.integers(2,size=(2,TRAIN))
    n = 64*rng.integers(2,size=TRAIN)
    return old,new,rng.binomial(n,q),n,rng.binomial(ai.M,q),rng.binomial(64,q)/64


def tape(seed):
    rng = np.random.default_rng([seed,512])
    index = rng.random((N,12)).argsort(1)
    kind,h = index//4,H[index%4]
    reveal = (index%2)==np.take_along_axis(rng.integers(2,size=(N,2)),(index%4)//2,axis=1)
    q = rng.random(h.shape)
    data = dict(kind=kind,h=h,reveal=reveal,q=q,log=rng.binomial(64,q),
                answers=rng.binomial(ai.M,q),future=rng.binomial(h,q),
                donor=rng.binomial(ai.M,rng.random(h.shape)))
    for key,p in [('half',.5),('near',.64)]:
        data[key+'_answers'] = rng.binomial(ai.M,p,h.shape)
        data[key+'_future'] = rng.binomial(h,p)
        data[key+'_log'] = rng.binomial(64,p,h.shape)
    return data


def public(t,actions,mode):
    old,new = actions[:,t['kind']]
    seen = new.astype(bool)
    if mode=='open':
        seen = np.ones_like(seen)
    if mode=='mixed':
        seen |= t['reveal']&(old!=new)
    if mode=='reverse':
        old,new = new,old
    key = mode+'_' if mode in ('half','near') else ''
    return old,new,t[key+'log']*seen,64*seen,t['h']


def restore(d):
    return tuple({p:d[name+'_'+p] for p in 'ubvdwe'} for name in ['rate','value'])


def pack(a):
    return np.packbits(a,axis=1)


def unpack(a):
    return np.unpackbits(a,axis=1,count=12).astype(bool)


def job(args):
    row,mode = args
    seed = int(row['seed'])
    p,actions,g,base = parent(seed)
    examples = archive(seed)
    nets,d = ai.train(np.random.default_rng([seed,511]),g,*examples)
    t = tape(seed)
    d.update(p=p,actions=actions,g=g,train_hash=digest(*examples),test_hash=digest(*t.values()))
    for label in MODES:
        obs = public(t,actions,label)
        buy,score = ai.purchase(nets,g,*obs)
        key = label+'_' if label in ('half','near') else ''
        revert = ai.settle(nets,g,*obs[:4],buy,lambda ix:t[key+'answers'][ix])
        d[label+'_buy'] = pack(buy)
        d[label+'_revert'] = pack(revert)
        d[label+'_paid_hits'] = t[key+'answers'][buy].astype('uint8')
        if label=='paid':
            d['swap_revert'] = pack(ai.settle(nets,g,*obs[:4],buy,lambda ix:t['donor'][ix]))
    meta = dict(row=row,base=base,n=N,train=TRAIN,m=ai.M,fee=ai.FEE,modes=MODES,
                order=['empty_one','zero_of_100','hundred_of_100'])
    path = ROOT/f'artifacts/audit_{seed}.zip'
    if mode=='fit':
        save(path,meta,d)
    h,r = read(path)
    assert h==meta
    same(d,r)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in COHORT]):
            print(report,flush=True)
