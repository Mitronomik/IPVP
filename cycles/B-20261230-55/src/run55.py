"""Recover a previously held property of the policy using diagnostic replay."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import csv,sys,hashlib
import monitor55 as mon

ROOT = Path(__file__).resolve().parents[1]
B54 = ROOT.parent/'B-20261230-54'
sys.path.insert(0,str(B54/'src'))
from run54 import a,c,read,save,same,package,make_summary,spending,digest,prior,B53
COHORT = list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
TRIALS,TOP = 1536,32


def parents(seed):
    file = B54/f'artifacts/goal_{seed}.zip'
    h,d = read(file)
    past,base,(tr,va) = package(seed)
    assert h['base']==base and np.array_equal(d['start'],past)
    assert np.array_equal(d['train_hash'],digest(*tr[1:]))
    assert np.array_equal(d['valid_hash'],digest(*va[1:]))
    return hashlib.sha256(file.read_bytes()).hexdigest(),d,tr,va


def candidates(seed,current,summary,model):
    rng = np.random.default_rng([seed,551])
    step = 10**rng.uniform(-2.2,.5,(TRIALS,1))
    pool = current+step*rng.normal(size=(TRIALS,len(current)))
    valid,features,keys = [],[],{}
    for i,theta in enumerate(pool):
        pair = a.masks(theta,32)
        routes = c.shapes(theta)
        if not pair.any(1).all() or any(min(s[:2])==0 for s in routes):
            continue
        keys[i] = np.packbits(pair).tobytes()
        valid.append(i)
        features.extend(summary(m,*r)[0] for m,r in zip(a.PREFIX,routes))
    assert valid
    values = np.full(TRIALS,-1.e4)
    values[valid] = c.utility(model,np.array(features)).reshape(-1,2).mean(1)
    seen,rank = set(),[]
    for j in np.argsort(-values,kind='stable'):
        if j in keys and keys[j] not in seen:
            rank.append(j)
            seen.add(keys[j])
        if len(rank)==TOP:
            break
    return pool,values,np.array(rank)


def job(args):
    row,mode = args
    seed = int(row['seed'])
    base,parent,tr,va = parents(seed)
    past,current = parent['start'],parent['full_final']
    rng = np.random.default_rng([seed,552])
    order = rng.permutation(3)
    hidden = rng.normal(size=(2,16))
    out = dict(past=past,current=current,order=order,hidden=hidden,
               train_hash=parent['train_hash'],valid_hash=parent['valid_hash'])
    def put(name,values):
        out.update({name+'_'+k:v for k,v in values.items()})
    def scan(name,theta,stream,shuffle=False):
        signals = mon.observe(mon.probe(seed,stream),a.masks(theta,32),order)
        if shuffle:
            signals = np.column_stack([rng.permutation(y) for y in signals.T])
        result = mon.fit(signals,hidden)
        put(name,result)
        return result['score']
    ref = scan('ref',past,0)
    now = scan('now',current,0)
    alarm = mon.detect(ref,now)
    scan('shuffled',current,0,True)
    scan('same',current,1)
    # The unrestricted arm runs even if the monitored arm does nothing.
    model = {k.removeprefix('full_model_'):v for k,v in parent.items() if k.startswith('full_model_')}
    summary,_ = make_summary(tr)
    pool,scores,rank = candidates(seed,current,summary,model)
    chosen = -1
    checked = []
    if alarm:
        test = mon.probe(seed,2)
        for j in rank:
            y = mon.observe(test,a.masks(pool[j],32),order)
            result = mon.fit(y,hidden)
            checked.append(result)
            if not mon.detect(ref,result['score']):
                chosen = int(j)
                break
    if checked:
        put('screen',{k:np.stack([r[k] for r in checked]) for k in checked[0]})
    final = pool[chosen] if chosen>=0 else current
    free = pool[rank[0]]
    out.update(dict(alarm=np.array([alarm]),pool=pool,scores=scores,rank=rank,
                    chosen=np.array([chosen]),final=final,free=free))
    for label,theta in [('free',free),('final',final)]:
        scan(label,theta,3)
        if label=='final' and chosen<0:
            continue
        policy = spending(seed,theta,tr,va)
        assert policy
        put(label+'_gate',policy)
    meta = dict(row=row,base=base,blocks=[len(tr[1]),len(va[1])],bits=32,
                checks=len(checked),limit=mon.LIMIT,diagnostic_rows=mon.N*2)
    path = ROOT/f'artifacts/recovery_{seed}.zip'
    if mode=='fit':
        save(path,meta,out)
    h,r = read(path)
    assert h==meta
    same(out,r)
    return f'{seed} {mode} OK {len(out)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in COHORT]):
            print(report,flush=True)
