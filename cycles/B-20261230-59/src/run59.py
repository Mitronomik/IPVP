"""Sample a single action in training. Freeze the planner before external probes."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys,csv

ROOT = Path(__file__).resolve().parents[1]
B58 = ROOT.parent/'B-20261230-58'
sys.path.insert(0,str(B58/'src'))
from run58 import (B55,read,save,same,hidden,profile,policy,D,ag,test,filehash,COHORT)
import agent59 as agent

SPLITS = {int(r['seed']):r['split'] for r in csv.DictReader((ROOT/'audit/cohort.csv').open())}
assert SPLITS==COHORT


def panel(seed,start):
    selected,counts = [],[0,0,0]
    for batch in range(4):
        rng = np.random.default_rng([seed,590,batch])
        pool = start+10**rng.uniform(-2.2,.5,(8192,1))*rng.normal(size=(8192,len(start)))
        ok = np.ones(len(pool),bool)
        n = np.zeros(len(pool),int)
        eight = np.zeros(len(pool),bool)
        for m in [*ag.OLD,*D]:
            idx = np.flatnonzero(ok)
            z = ag.logits(pool[idx],m)>0
            bad = (~z.any(1).all(1))|z.all(2).any(1)
            if m in ag.OLD:
                ok[idx[bad]] = False
            else:
                n[idx[bad]] += 1
                if m==8:
                    eight[idx[bad]] = True
                ok[n>1] = False
        for i in np.flatnonzero(ok):
            c = 0 if n[i]==0 else (1 if eight[i] else 2)
            if counts[c] < (32,32,64)[c]:
                selected.append((8192*batch+i,pool[i]))
                counts[c] += 1
    return np.array([k for k,z in selected]),np.stack([z for k,z in selected])


def draw(rng):
    old = np.sort(rng.choice(D,21,replace=False))
    radius = rng.integers(1,13)
    near = abs(D[:,None]-old).min(1)<=radius
    seen = np.isin(D,old)|(near&(rng.random(len(D))<.5))
    keep = np.sort(rng.choice(72,8,replace=False)) if rng.random()<.5 else np.full(8,-1)
    return old,radius,seen,keep


def source(seed,group):
    if group=='fresh':
        return B55/f'artifacts/recovery_{seed}.zip'
    if group=='B58':
        return B58/f'artifacts/fresh_{seed}.zip'
    return B58/f'A/artifacts/stress_{seed}.zip'


def process(arg):
    seed,group = arg
    train = SPLITS[seed]=='train'
    path = source(seed,group)
    _,base = read(path)
    fresh = group=='fresh'
    assert fresh or not train
    if fresh:
        ids,weights = panel(seed,base['current'])
    else:
        ids,weights = base['ids'],base['weights']
    rng = np.random.default_rng([seed,591])
    explore = np.random.default_rng([seed,592])
    rows,xs,scores = [],[],[]
    h = hidden(seed)
    for i,(k,z) in enumerate(zip(ids,weights)):
        signal = profile(z)
        linear = policy.predict(signal,h,linear=True)
        full = policy.predict(signal,h)
        for rep in range(20 if fresh else 16):
            if fresh:
                old,radius,seen,keep = draw(rng)
            else:
                ix = i*16+rep
                if not base['silent'][ix]:
                    continue
                assert base['index'][ix]==k and base['rep'][ix]==rep
                old,radius,keep = (base[key][ix] for key in ('old','radius','keep'))
                seen = np.unpackbits(base['seen'][ix])[:len(D)].astype(bool)
            n = full if keep[0]<0 else policy.predict(signal,h,keep)
            if n[seen,1].max()>0:
                assert fresh
                continue
            req,x,risk = agent.plans(old,radius,seen,n,linear)
            if not fresh:
                np.testing.assert_array_equal(req[:3],base['requests'][ix])
            row = dict(index=k,rep=rep,requests=req)
            if fresh:
                row.update(old=old.astype('i1'),radius=np.int8(radius),
                           keep=keep.astype('i1'),seen=np.packbits(seen))
            if train:
                action = explore.choice(np.flatnonzero(req[:7,0]>=0))
                code,res = test(z,*req[action])
                row.update(explore=action,code=code,responses=res)
                xs.append(x[action])
            else:
                xs.append(x)
                scores.append(risk)
            rows.append(row)
    data = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    if fresh:
        data.update(ids=ids,weights=weights)
    meta = dict(seed=seed,group=group,train=train,parent=filehash(path),
                initial=len(ids)*(20 if fresh else 16),silent=len(rows))
    return meta,data,np.stack(xs),np.array(scores)


def freeze(name,meta,d,mode):
    path = ROOT/'artifacts'/(name+'.zip')
    if mode=='fit':
        save(path,meta,d)
    h,r = read(path)
    assert h==meta
    same(d,r)
    print(name,len(d),filehash(path),flush=True)


def run(mode):
    train = [(s,'fresh') for s in SPLITS if SPLITS[s]=='train']
    hold = [(s,g) for s in SPLITS if SPLITS[s]=='test' for g in ('fresh','B58','B58A')]
    with ProcessPoolExecutor(5) as pool:
        x,y = [],[]
        for meta,d,features,_ in pool.map(process,train):
            freeze('train_'+str(meta['seed']),meta,d,mode)
            x.append(features)
            y.append(d['code']>0)
        x,y = np.concatenate(x),np.concatenate(y).astype(float)
        nets = {key:agent.fit(x,y,key=='shuffled') for key in ('learned','shuffled')}
        freeze('policy',dict(episodes=len(x)),{tag+'_'+k:v for tag,net in nets.items()
                                           for k,v in net.items()},mode)
        for meta,d,features,risk in pool.map(process,hold):
            seed,group = meta['seed'],meta['group']
            rng = np.random.default_rng([seed,594,('fresh','B58','B58A').index(group)])
            d.update(agent.choose(features,d['requests'],risk,nets,rng))
            freeze(group+'_'+str(seed),meta,d,mode)


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'])
    run(sys.argv[1])
