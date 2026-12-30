"""Prepare, seal and replay training and intentions. No test continuations here."""
import csv,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
B59 = ROOT.parent/'B-20261230-59'
sys.path.insert(0,str(B59/'src'))
from run59 import B55,read,save,same,hidden,profile,policy,D,ag,test,filehash,draw,SPLITS
import agent60 as net

assert SPLITS=={int(r['seed']):r['split'] for r in csv.DictReader((ROOT/'audit/cohort.csv').open())}
STORE = ROOT/'artifacts'
REPS = 24


def panel(seed,start):
    chosen,counts = [],[0,0]
    for batch in range(4):
        rng = np.random.default_rng([seed,600,batch])
        pool = start+10**rng.uniform(-2.2,.5,(8192,1))*rng.normal(size=(8192,len(start)))
        ok = np.ones(len(pool),bool)
        n = np.zeros(len(pool),int)
        eight = np.zeros(len(pool),bool)
        for m in [*ag.OLD,*D]:
            idx = np.flatnonzero(ok)
            y = ag.logits(pool[idx],m)>0
            bad = idx[(~y.any(1).all(1))|y.all(2).any(1)]
            if m in ag.OLD:
                ok[bad] = False
            else:
                n[bad] += 1
                if m==8:
                    eight[bad] = True
                ok[n>1] = False
        for i in np.flatnonzero(ok&(n==1)):
            c = int(not eight[i])
            if counts[c] < (32,64)[c]:
                chosen.append((batch*8192+i,pool[i]))
                counts[c] += 1
    assert len(chosen)>0
    return np.array([k for k,_ in chosen]),np.stack([z for _,z in chosen])


def partial(y):
    # The first sixteen samples of the old profile are the length-16 grid.
    xp,x = ag.grid(16),ag.X
    i = np.clip(np.searchsorted(xp,x)-1,0,14)
    f = (x-xp[i])/(xp[i+1]-xp[i])
    return y[i]+f[:,None]*(y[i+1]-y[i])


def alternatives(seed,n,idx):
    if n==1:
        return idx.copy()
    u = np.random.default_rng([seed,602]).integers(n-1,size=len(idx))
    return u+(u>=idx)


def masks(d):
    return [net.regions(o,r,np.unpackbits(s)[:len(D)].astype(bool))
           for o,r,s in zip(d['old'],d['radius'],d['seen'])]


def proposals(seed,signals,idx,areas):
    tables = [net.forecasts(y,hidden(seed)) for y in signals]
    plans = [net.propose(mask,tables[i]) for mask,i in zip(areas,idx)]
    return tuple(np.stack(col) for col in zip(*plans))


def prepare(seed):
    train = SPLITS[seed]=='train'
    path = B55/f'artifacts/recovery_{seed}.zip'
    ids,weights = panel(seed,read(path)[1]['current'])
    idx = np.repeat(np.arange(len(ids)),REPS)
    rng = np.random.default_rng([seed,601])
    draws = [draw(rng) for _ in idx]
    d = dict(ids=ids,weights=weights,idx=idx.astype('i2'),
             old=np.stack([r[0] for r in draws]).astype('i1'),
             radius=np.array([r[1] for r in draws],dtype='i1'),
             seen=np.stack([np.packbits(r[2]) for r in draws]))
    regions = masks(d)
    signals = np.stack([profile(z) for z in weights])
    req,x0,_ = proposals(seed,np.round(signals,4),idx,regions)
    valid = req[:,:,0]>=0
    d['preview'] = req
    meta = dict(seed=seed,train=train,parent=filehash(path),episodes=len(idx))
    if not train:
        small,xp,_ = proposals(seed,[partial(y) for y in signals],idx,regions)
        d['partial_preview'] = small
        return meta,d,x0,xp
    rng = np.random.default_rng([seed,603])
    substitute = alternatives(seed,len(ids),idx)
    active = np.where(rng.random(len(idx))<.2,substitute,idx)
    trial,x1,_ = proposals(seed,signals,active,regions)
    action = np.where(valid,rng.random(valid.shape),-1).argmax(1)
    log = [test(weights[k],*r[j]) for k,r,j in zip(active,trial,action)]
    d.update(active=active.astype('i2'),requests=trial,action=action.astype('i1'),
             code=np.array([r[0] for r in log],dtype='i1'),responses=np.stack([r[1] for r in log]))
    return meta,d,x0,x1


def freeze(tag,meta,d,mode):
    path = STORE/(tag+'.zip')
    if mode=='fit':
        save(path,meta,d)
    h,r = read(path)
    assert h==meta
    same(d,r)
    print(tag,len(d),filehash(path),flush=True)


def run(mode):
    with ProcessPoolExecutor(5) as pool:
        parts = []
        for h,d,x0,x1 in pool.map(prepare,[s for s in SPLITS if SPLITS[s]=='train']):
            freeze('train_'+str(h['seed']),h,d,mode)
            parts.append((x0,x1,d['preview'][:,:,0]>=0,d['action'],(d['code']>0).astype(float)))
        models = net.learn(*(np.concatenate(chunk) for chunk in zip(*parts)))
        freeze('models',dict(n=sum(len(part[0]) for part in parts)),
               {arm+'_'+k:v for arm,values in models.items() for k,v in values.items()},mode)
        for h,d,x0,xp in pool.map(prepare,[s for s in SPLITS if SPLITS[s]=='test']):
            valid = d['preview'][:,:,0]>=0
            for prefix,x in [('',x0),('partial_',xp)]:
                p = net.nn.predict(x,models['initial'])
                d[prefix+'prob'] = p
                d[prefix+'intent'] = net.select(p,valid)
            freeze('plan_'+str(h['seed']),h,d,mode)


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    run(sys.argv[1])
