"""Reconstruct B52A's paid blocks. No new outcomes and no future tape."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,hashlib,sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B52 = ROOT.parent/'B-20261230-52'
sys.path.insert(0,str(B52/'src'))
from run52 import KNOWN,TRAIN,VALID,ai,learn,issue,parent,read,save,same,digest
from only52 import stream
import agent53 as a

COHORT = list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
SIZES = (12,16,20,24,28,32,40,64)


def prior(seed):
    file = B52/f'A/artifacts/only_{seed}.zip'
    h,d = read(file)
    nets,g,actions,sha = parent(seed)
    assert h['base']==sha and int(h['row']['seed'])==seed
    return nets,g,actions,d,hashlib.sha256(file.read_bytes()).hexdigest()


def logs(seed,key,count,nets,g,actions,expected):
    data = []
    for i,n in enumerate(KNOWN):
        ids,k,ans = stream(seed,key,n,count)
        x,m = issue(n,nets,g,actions,ids,k,learn.PRICE)
        j = ans[m]
        assert np.array_equal(digest(ids,k,m,j),expected[i])
        rng = np.random.default_rng([seed,key+10,n])
        # Exact prefix counts of a uniformly shuffled existing multiset.
        part = rng.hypergeometric(j,32-j,16)
        rest = j-part
        middle = rng.hypergeometric(rest,16-rest,8)
        hits = np.column_stack((part,part+middle,j))
        old,new = actions[:,ids[m]]
        states = np.column_stack((np.full(len(j),n),k[m],old,new))
        data.append((states,hits,x[m],np.nonzero(m)[0]+count*i))
    st,hits,x,ep = [np.concatenate(v) for v in zip(*data)]
    states,idx = np.unique(st,axis=0,return_inverse=True)
    return a.Tasks(states,nets[0],g),idx,hits,x,ep


def job(args):
    row,mode,extra = args
    if extra:
        from functools import partial
        from matched53 import match as prepare,objective as criterion
        objective = partial(criterion,joint=extra=='B')
    else:
        prepare,objective = a.prepare,a.objective
    dest = ROOT/extra if extra else ROOT
    seed = int(row['seed'])
    nets,g,actions,prev,base = prior(seed)
    train = logs(seed,520,TRAIN,nets,g,actions,prev['train_hash'])
    valid = logs(seed,521,VALID,nets,g,actions,prev['valid_hash'])
    for items,total in [(train,TRAIN),(valid,VALID)]:
        assert len(items[1])==total*len(KNOWN)*2
    tr = prepare(*train[:3])
    va = prepare(*valid[:3])
    init,theta,loss,history = a.search(seed,objective(train[0],tr))
    _,blind,control,bhistory = a.search(seed,objective(train[0],tr,True))
    score = objective(valid[0],va)
    bias,fixed = [a.signal(*valid[:3],valid[4],VALID*len(KNOWN),flag) for flag in (False,True)]
    adopt = bool(bias[-1] and score(theta)<score(init))
    final = theta if adopt else init
    roles = {f'mask_{m}':a.masks(final,m) for m in SIZES}
    d = dict(init=init,theta=theta,final=final,blind=blind,loss=loss,history=history,
             null_loss=control,null_history=bhistory,bias=bias,fixed=fixed,
             validation=np.array([score(init),score(theta),adopt]),
             train_hash=digest(*train[1:]),valid_hash=digest(*valid[1:]),**roles)
    route = a.counts(roles['mask_32'])
    # Never silently replace a degenerate route by an independent benchmark.
    invalid = min(route[:2])==0
    if not invalid:
        def labels(data):
            tasks,idx,hits,x,ep = data
            return x,tasks.value(32,*route)[idx,hits[:,2]],ep
        x,y,_ = labels(train)
        model,trace = learn.fit(seed,x,y)
        d.update({'gate_'+k:v for k,v in dict(**model,**trace).items()})
        d['gate_validation'] = learn.evidence(model,*labels(valid),VALID*len(KNOWN))
    meta = dict(row=row,base=base,train=len(train[1]),valid=len(valid[1]),
                prefix=list(a.PREFIX),invalid=invalid,bits=32)
    if extra:
        meta['target'] = 'matched_action' if extra=='A' else 'joint'
    file = dest/f'artifacts/roles_{seed}.zip'
    if mode=='fit':
        save(file,meta,d)
    h,r = read(file)
    assert h==meta
    same(d,r)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(file.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay') and sys.argv[3:] in ([],['A'],['B'])
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode,sys.argv[3] if len(sys.argv)>3 else '') for row in COHORT]):
            print(report,flush=True)
