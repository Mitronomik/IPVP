"""Refit after excluding every disjoint assignment. No adoption threshold."""
import numpy as np
from run54 import ROOT,COHORT,read,save,same,package,make_summary,a,c,ProcessPoolExecutor,hashlib,sys

DEST = ROOT/'A'
MAIN = [int(r['seed']) for r in COHORT if r['group']=='main' and r['origin']=='16']
REPS = 6


def permute(seed,lengths,rep):
    key = np.arange(len(lengths))
    if rep:
        rng = np.random.default_rng([seed,545,rep])
        for m in a.PREFIX:
            ix = np.flatnonzero(lengths==m)
            key[ix] = rng.permutation(ix)
    return key


def job(args):
    seed,mode = args
    parent = ROOT/f'artifacts/goal_{seed}.zip'
    _,d = read(parent)
    keep = d['examples'][:,3]>0
    lengths = d['examples'][keep,0]
    x,y = d['features'][keep],d['labels'][keep,:2]
    _,_,(train,_) = package(seed)
    features,_ = make_summary(train)
    tests = np.array([(m,z,1,0) for m in a.PREFIX for z in range(1,m)])
    tx = np.array([features(*z)[0] for z in tests])
    arrays = dict(keep=keep,tests=tests,x=tx)
    for rep in range(REPS+1):
        order = permute(seed,lengths,rep)
        arrays[f'order_{rep}'] = order
        for world in (0,1):
            model = c.fit(seed,x,y[order,world])
            prefix = f'r{rep}_w{world}_'
            scores = c.utility(model,tx)
            chosen = []
            for m in a.PREFIX:
                ix = np.flatnonzero(tests[:,0]==m)
                chosen.append(ix[scores[ix].argmax()])
            arrays.update({prefix+k:v for k,v in model.items()})
            arrays[prefix+'scores'] = scores
            arrays[prefix+'chosen'] = np.array(chosen)
    meta = dict(seed=seed,base=hashlib.sha256(parent.read_bytes()).hexdigest(),
                retained=len(x),removed=int((~keep).sum()))
    path = DEST/f'artifacts/transfer_{seed}.zip'
    if mode=='fit':
        save(path,meta,arrays)
    h,r = read(path)
    assert h==meta
    same(arrays,r)
    return f'{seed} {mode} OK {len(r)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(s,mode) for s in MAIN]):
            print(report,flush=True)
