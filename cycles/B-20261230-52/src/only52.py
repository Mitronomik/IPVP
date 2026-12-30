"""B52A. No future outcomes generated for learning or deployment selection."""
from concurrent.futures import ProcessPoolExecutor
import hashlib,sys
import numpy as np
from run52 import (ROOT,COHORT,KNOWN,TRAIN,VALID,learn,ai,issue,save,read,same,
                   parent,digest)

A = ROOT/'A'
ARMS = ('learned','shuffle','reuse')


def stream(seed,key,n,size):
    rng = np.random.default_rng([seed,key,n])
    ids = rng.random((size,12)).argsort(1)//4
    q = rng.random(ids.shape)
    return ids,rng.binomial(n,q),rng.binomial(ai.M,q)


def effects(n,nets,g,actions,ids,k,paid,read_block):
    y = read_block(paid)
    hits = k[paid]
    old,new = actions[:,ids[paid]]
    def use(x,m):
        back = ai.rollback(nets[0],g,old,new,x,np.full_like(x,m))
        return np.where(back,old,new)
    start = use(hits,n)
    fraction = y/ai.M
    loo = np.zeros(len(y))
    for bit,weight in [(1,fraction),(0,1-fraction)]:
        # Cases with no such bit have zero weight.
        left = np.clip(y-bit,0,ai.M-1)
        change = use(hits+left,n+ai.M-1)-start
        loo += weight*change*g[bit]*learn.H
    change = use(hits+y,n+ai.M)-start
    reuse = change*(g[0]+fraction*(g[1]-g[0]))*learn.H
    return loo,reuse


def logs(seed,key,sizes,count,nets,g,actions):
    rows,hashes = [],[]
    for i,n in enumerate(sizes):
        ids,k,ans = stream(seed,key,n,count)
        x,m = issue(n,nets,g,actions,ids,k,learn.PRICE)
        a,b = effects(n,nets,g,actions,ids,k,m,lambda ix:ans[ix])
        rows.append((x[m],a,b,i*count+np.nonzero(m)[0]))
        hashes.append(digest(ids,k,m,ans[m]))
    return (*[np.concatenate(v) for v in zip(*rows)],np.stack(hashes))


def job(args):
    row,mode = args
    seed = int(row['seed'])
    nets,g,actions,base = parent(seed)
    train = logs(seed,520,KNOWN,TRAIN,nets,g,actions)
    val = logs(seed,521,KNOWN,VALID,nets,g,actions)
    control = logs(seed,521,(0,),VALID,nets,g,actions)
    d = dict(train_hash=train[-1],valid_hash=val[-1],control_hash=control[-1],
             records=np.array([len(r[0]) for r in [train,val,control]]))
    for tag in ARMS:
        j = 2 if tag=='reuse' else 1
        net,trace = learn.fit(seed,train[0],train[j],tag=='shuffle')
        d.update({tag+'_'+key:a for key,a in dict(**net,**trace).items()})
        for key,data,size in [('validation',val,VALID*len(KNOWN)),('control',control,VALID)]:
            d[tag+'_'+key] = learn.evidence(net,data[0],data[j],data[3],size)
    meta = dict(row=row,base=base,arms=list(ARMS),feedback='32 paid probes only')
    file = A/f'artifacts/only_{seed}.zip'
    if mode=='fit':
        save(file,meta,d)
    h,r = read(file)
    assert h==meta
    same(d,r)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(file.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in COHORT]):
            print(report,flush=True)
