"""Closed loop. The trial planner never receives the role network's weights."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,sys,hashlib
import numpy as np
import agent56 as ag

ROOT = Path(__file__).resolve().parents[1]
B55 = ROOT.parent/'B-20261230-55'
sys.path.insert(0,str(B55/'src'))
from run55 import parents,read,save,same,digest,a,spending
COHORT = list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
SEEDS = [int(row['seed']) for row in COHORT]


def load(seed):
    root = B55/f'artifacts/recovery_{seed}.zip'
    path = B55/f'A/artifacts/transfer_{seed}.zip'
    h,r = read(path)
    assert h['base']==hashlib.sha256(root.read_bytes()).hexdigest()
    assert int(h['row']['seed'])==seed
    return r['multi'],hashlib.sha256(path.read_bytes()).hexdigest()


def profile(theta):
    # Instrument the prethreshold responses on the old lengths only.
    return np.vstack([ag.logits(theta[None,:],m)[0] for m in ag.OLD])


def test(theta,m,j):
    # Return measured responses to zero, all ones and exactly one pulse.
    channels = a.masks(theta,m).astype(float)
    inputs = np.zeros((3,m))
    inputs[1] = 1
    inputs[2,j] = 1
    y = inputs @ channels.T / np.maximum(channels.sum(1),1)
    missing = (y[1]==y[0]).any()
    linked = (y[2]!=y[0]).all()
    return int(missing)+2*int(linked),y


def hidden(seed):
    return np.random.default_rng([seed,560]).normal(size=(2,64))


def loop(seed,arm,start,donor,repair):
    current = start
    h = hidden(seed)
    used,log,saved = [],[],{}
    random = ag.draw(seed)
    for i in range(ag.LIMIT):
        if arm=='random':
            case = random[i]
        else:
            observation = donor if arm=='foreign' else profile(current)
            forecast,beta,scale = ag.propose(observation,h,linear=arm=='linear')
            saved[f'forecast_{i}'] = forecast
            saved[f'profile_{i}'] = observation
            if beta is not None:
                saved[f'beta_{i}'] = beta
                saved[f'scale_{i}'] = scale
            case = ag.choose(forecast,[m for m,j in used])
            if case is None:
                break
        m,j = case
        used.append(case)
        failure,y = test(current,m,j)
        candidate,count,margin = -1,0,0.
        if failure:
            candidate,count,margin = repair.select(used)
            if candidate>=0:
                current = repair.pool[candidate]
        log.append([i,m,j,failure,candidate,count,margin,*y.ravel()])
    saved.update(log=np.array(log,dtype=float).reshape(-1,13),final=current)
    return saved


def job(args):
    seed,mode = args
    donor_seed = SEEDS[(SEEDS.index(seed)+1)%len(SEEDS)]
    start,base = load(seed)
    donor,source = load(donor_seed)
    pool = ag.trials(seed,start)
    repair = ag.Repair(pool,int(a.masks(start,32)[0].sum()))
    result = dict(start=start,hidden=hidden(seed),pool_hash=digest(pool),
                  margins=repair.initial,distance=repair.distance)
    for arm in ag.ARMS:
        data = loop(seed,arm,start,profile(donor),repair)
        result.update({arm+'_'+k:v for k,v in data.items()})
    _,_,tr,va = parents(seed)
    result.update(train_hash=digest(*tr[1:]),valid_hash=digest(*va[1:]))
    gates = {}
    for arm in ag.ARMS:
        theta = result[arm+'_final']
        if not np.array_equal(theta,start):
            key = a.counts(a.masks(theta,32))
            if key not in gates:
                gates[key] = spending(seed,theta,tr,va)
            assert gates[key]
            result.update({arm+'_gate_'+k:v for k,v in gates[key].items()})
    meta = dict(seed=seed,base=base,donor=donor_seed,source=source,
                blocks=[len(tr[1]),len(va[1])],bits=32)
    path = ROOT/f'artifacts/tester_{seed}.zip'
    if mode=='fit':
        save(path,meta,result)
    header,out = read(path)
    assert header==meta
    same(result,out)
    return f'{seed} {mode} OK {len(out)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(s,mode) for s in SEEDS]):
            print(report,flush=True)
