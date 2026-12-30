"""B58A. Frozen policy, no fault at length eight, target-independent initial coverage."""
from run58 import (ROOT,B55,read,save,same,filehash,policy,hidden,profile,COHORT,
                   sys,np,ag,D,ProcessPoolExecutor)

A = ROOT/'A'
NET = ROOT/'artifacts/policy.zip'


def batch(seed,b,start):
    rng = np.random.default_rng([seed,585,b])
    pool = start+10**rng.uniform(-2.2,.5,(8192,1))*rng.normal(size=(8192,len(start)))
    ok = np.ones(len(pool),bool)
    n = np.zeros(len(pool),int)
    for m in [*ag.OLD,*D]:
        idx = np.flatnonzero(ok)
        z = ag.logits(pool[idx],m)>0
        bad = (~z.any(1).all(1))|z.all(2).any(1)
        if m in ag.OLD or m==8:
            ok[idx[bad]] = False
        else:
            n[idx[bad]] += 1
            ok[n>1] = False
    return [(8192*b+i,int(n[i]),pool[i]) for i in np.flatnonzero(ok)]


def collect(seed):
    source = B55/f'artifacts/recovery_{seed}.zip'
    start = read(source)[1]['current']
    cases = [row for b in range(8) for row in batch(seed,b,start)]
    selected = sorted([row for flag in (0,1) for row in [r for r in cases if r[1]==flag][:32]])
    rng = np.random.default_rng([seed,586])
    h = hidden(seed)
    rows = []
    for k,_,z in selected:
        signal = profile(z)
        linear = policy.predict(signal,h,linear=True)
        full = policy.predict(signal,h)
        for rep in range(16):
            old = np.sort(rng.choice(D,21,replace=False))
            radius = rng.integers(1,13)
            near = abs(D[:,None]-old).min(1)<=radius
            seen = np.isin(D,old)|(near&(rng.random(len(D))<.5))
            keep = np.full(8,-1)
            n = full
            if rng.random()<.5:
                keep = np.sort(rng.choice(72,8,replace=False))
                n = policy.predict(signal,h,keep)
            x,req,risk = policy.plan(old,radius,seen,n,linear)
            rows.append(dict(index=k,rep=rep,keep=keep,old=old,radius=radius,seen=np.packbits(seen),
                    x=x,requests=req,risk=risk,silent=(n[seen,1]<=0).all()))
    d = {key:np.stack([r[key] for r in rows]) for key in rows[0]}
    d.update(ids=np.array([r[0] for r in selected]),weights=np.stack([r[2] for r in selected]))
    _,net = read(NET)
    for tag in ('learned','shuffled'):
        params = {name:net[tag+'_'+name] for name in ('w','b','u','c')}
        p,action = policy.decide(d['x'],d['requests'],params)
        d[tag+'_prob'] = p
        d[tag] = np.where(d['silent'],action,-1)
    avail = d['requests'][:,:,0]>=0
    d['random'] = np.where(avail,np.random.default_rng([seed,584,2]).random(avail.shape),-1).argmax(1)
    d['greedy'] = np.where(d['risk'].max(1)>0,d['risk'].argmax(1),3)
    return dict(seed=seed,archive=False,train=False,base=filehash(source),net=filehash(NET)),d


def freeze(mode):
    with ProcessPoolExecutor(5) as pool:
        for meta,d in pool.map(collect,[s for s in COHORT if COHORT[s]=='test']):
            path = A/'artifacts'/('stress_'+str(meta['seed'])+'.zip')
            if mode=='fit':
                save(path,meta,d)
            m,w = read(path)
            assert m==meta
            same(w,d)
            print(path.name,len(d),filehash(path),flush=True)


def score():
    import score58 as sc
    import pandas as pd
    sc.OUT = A/'results'
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(sc.evaluate,sorted((A/'artifacts').glob('stress_*.zip'))))
    counts = pd.DataFrame([c for c,r in results])
    counts.to_csv(sc.OUT/'cohort.csv',index=False)
    print(counts.groupby('split').sum().drop(columns='seed').to_string())
    df = pd.DataFrame([row for c,rows in results for row in rows])
    assert not (df.sizes=='8').any()
    df.to_csv(sc.OUT/'cases.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    sc.summary(df)


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'],['score'])
    if sys.argv[1]=='score':
        score()
    else:
        freeze(sys.argv[1])
