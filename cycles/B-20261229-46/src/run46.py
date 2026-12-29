"""Generate experience, freeze the policy, collect masked trajectories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import hashlib
import sys
import numpy as np
import agent46 as agent

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261228-15/src'))
from apparatus import save,read,same
COHORT = list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
M = np.array([4,8,12,16,24,32,48,64,96,192])
TRAIN, N = 2**21, 1024
SKEW = [33,7,3,1,1,1,1,1]


def chance(r):
    # Each entry in r corresponds to four parents with identical multiplicity.
    r = np.asarray(r)
    assert r.sum()==48 and min(r)>=1
    return 4*int((r*(r-1)).sum())/(192*191)


def uneven(m):
    return [49-m//4]+[1]*(m//4-1)


def tape(rng,m,skew=False):
    p = rng.beta(3+.75*m,1+.25*m)
    prob = (192/m-1)/191
    if skew:
        prob = np.array([chance(uneven(int(k))) for k in m])
    # Exact count law for independent pairs sampled with replacement across pairs.
    hits = rng.binomial(agent.BLOCK,prob[:,None],size=(len(m),agent.LIMIT)).astype('int8')
    extra = rng.binomial(24,p).astype('int8')
    final = rng.binomial(64,p).astype('int8')
    return dict(p=p,hits=hits,extra=extra,final=final)


def fit(seed):
    rng = np.random.default_rng([seed,460])
    d = tape(rng,rng.choice(M,TRAIN))
    del d['p']
    digest = hashlib.sha256()
    for a in d.values():
        digest.update(a.tobytes())
    nets, data = agent.train(rng,d['hits'],d['extra'],d['final'])
    data['signature'] = np.frombuffer(digest.digest(),'uint8')
    return nets,data


def restore(d):
    return [{k:d[f't{t}_'+k] for k in 'ubvdwe'} for t in range(agent.LIMIT+1)]


def simulate(seed,nets):
    rng = np.random.default_rng([seed,461])
    m = np.repeat(M,N)
    d = tape(rng,m)
    def play(hits,fee=0,fixed=None):
        return agent.decide(nets,len(hits),fee,lambda ix,t:hits[ix,t],fixed)
    d['free'] = np.stack([play(d['hits'],i) for i in range(len(agent.FEES))])
    d['fixed'] = np.stack([play(d['hits'],0,t) for t in range(agent.LIMIT+1)])
    d['perm'] = rng.permutation(len(m)).astype('int16')
    d['swap'] = play(d['hits'][d['perm']])
    skew = tape(rng,m,True)
    d.update({'skew_'+k:v for k,v in skew.items()})
    d['skew_free'] = play(skew['hits'])
    assert chance(SKEW)==chance([24,24])
    pair = tape(rng,np.repeat([8,32],N))
    pair['hits'][N:] = pair['hits'][:N]
    d.update({'pair_'+k:v for k,v in pair.items()})
    d['pair_free'] = play(pair['hits'])
    return d


def job(args):
    row,mode = args
    seed = int(row['seed'])
    path = ROOT/f'artifacts/depth_{seed}.zip'
    meta = dict(row=row,m=M.tolist(),fees=agent.FEES.tolist(),train=TRAIN,n=N,
                codes=['reserve','buy','continue'],missing=-1,skew_pair=SKEW)
    nets,data = fit(seed)
    data.update(simulate(seed,nets))
    if mode=='fit':
        save(path,meta,data)
    h,d = read(path)
    assert h==meta
    same(data,d)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job, [(row,mode) for row in COHORT]):
            print(report,flush=True)
