"""Separate profile acquisition, generator design, confirmation and repair."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys,hashlib,csv

ROOT = Path(__file__).resolve().parents[1]
A = ROOT/'A'
B56 = ROOT.parent/'B-20261230-56'
sys.path.insert(0,str(B56/'src'))
from run56 import B55,read,save,same,hidden,profile,test,ag,a,parents,spending,digest
import generator57 as g


def cohort(root):
    return [int(r['seed']) for r in csv.DictReader((root/'audit/cohort.csv').open())]


def outcome(theta,requests):
    results = np.full((g.LIMIT,7),-1.)
    for i,(m,j) in enumerate(requests):
        if m>=0:
            failure,signals = test(theta,m,j)
            results[i] = np.r_[failure,signals.ravel()]
    return results


def repair_pool(seed,start):
    rng = np.random.default_rng([seed,573])
    sigma = 10**rng.uniform(-4,-.5,(4096,1))
    return start+sigma*rng.normal(size=(4096,len(start)))


def archive(root,seed,mode,meta,arrays):
    path = root/f'artifacts/generator_{seed}.zip'
    if mode=='fit':
        save(path,meta,arrays)
    h,r = read(path)
    assert h==meta
    same(r,arrays)
    return f'{seed} {mode} OK {len(r)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


def job(args):
    seed,mode = args
    path = B56/f'artifacts/tester_{seed}.zip'
    _,d = read(path)
    start = d['self_final']
    history = [(int(r[1]),int(r[2])) for r in d['self_log']]
    # The plan is completed before any new response is acquired.
    result = g.plan(profile(start),hidden(seed),np.array(ag.OPEN),seed,0)
    result['start'] = start
    pool = repair_pool(seed,start)
    result['pool_hash'] = digest(pool)
    repair = ag.Repair(pool,int(a.masks(start,32)[0].sum()))
    _,_,tr,va = parents(seed)
    result.update(train_hash=digest(*tr[1:]),valid_hash=digest(*va[1:]))
    gates = {}
    for arm in g.ARMS:
        requested = result[arm+'_requests']
        obs = outcome(start,requested)
        changed = bool(result[arm+'_proposed'][0] and
            any(r[0]>0 and m not in ag.OPEN for (m,j),r in zip(requested,obs)))
        result[arm+'_installed'] = result[arm+'_lengths'] if changed else result['old']
        result[arm+'_responses'] = obs
        known = history+[(int(m),int(j)) for m,j in requested if m>=0]
        choice = repair.select(known) if (obs[:,0]>0).any() else (-1,0,0.)
        j = choice[0]
        final = pool[j] if j>=0 else start
        result[arm+'_choice'] = np.array(choice)
        result[arm+'_final'] = final
        if j>=0:
            key = a.counts(a.masks(final,32))
            if key not in gates:
                gates[key] = spending(seed,final,tr,va)
            result.update({arm+'_gate_'+k:v for k,v in gates[key].items()})
    meta = dict(seed=seed,base=hashlib.sha256(path.read_bytes()).hexdigest(),
              history=[list(r) for r in history],blocks=[len(tr[1]),len(va[1])])
    return archive(ROOT,seed,mode,meta,result)


def panel(pool):
    count = 0
    for i,z in enumerate(pool):
        masks = [a.masks(z,m) for m in ag.OLD]
        if all(pair.any(1).all() and not pair.all(0).any() for pair in masks):
            yield i
            count += 1
            if count==128:
                break


def subset(seed,index):
    rng = np.random.default_rng([seed,570,index])
    return np.sort(rng.choice(g.DOMAIN,len(ag.OPEN),replace=False))


def transfer(args):
    seed,mode = args
    file = B55/f'artifacts/recovery_{seed}.zip'
    _,d = read(file)
    ids = np.array(list(panel(d['pool'])),dtype=int)
    entries = []
    for i in ids:
        z = d['pool'][i]
        old = subset(seed,i)
        plan = g.plan(profile(z),hidden(seed),old,seed,i)
        # Shared hidden weights and every intermediate generation are reproducible.
        for key in ('learned_trace','linear_trace'):
            plan[key] = plan[key][-1]
        for key in ('neural','linear','hidden','profile'):
            del plan[key]
        entries.append(plan)
    arrays = dict(indices=ids,hidden=hidden(seed))
    if entries:
        arrays.update({k:np.stack([p[k] for p in entries]) for k in entries[0]})
    meta = dict(seed=seed,base=hashlib.sha256(file.read_bytes()).hexdigest(),cases=len(ids))
    return archive(A,seed,mode,meta,arrays)


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay') and sys.argv[3:] in ([],['A'])
    aux = len(sys.argv)>3
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(transfer if aux else job,[(s,mode) for s in cohort(A if aux else ROOT)]):
            print(report,flush=True)
