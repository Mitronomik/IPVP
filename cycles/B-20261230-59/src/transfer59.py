"""B59A controlled precision and alignment test on new random environments."""
from run59 import (ROOT,ProcessPoolExecutor,np,sys,read,save,same,filehash,SPLITS,
                   policy,agent,profile,hidden,D,test,draw)
A = ROOT/'A'
ORIGINAL = ROOT/'artifacts/policy.zip'
ZERO = ['learned','reverse','only_first','only_last','force_first','force_last','single']


def source(seed,group):
    assert group=='fresh'
    return ROOT/'artifacts'/f"{'train' if SPLITS[seed]=='train' else 'fresh'}_{seed}.zip"


def distort(n,l,coarse,lag):
    n,l = n.copy(),l.copy()
    t = (n,l)[coarse]
    t[:,1] = .02*np.rint(t[:,1]/.02)
    n[:,0] = (n[:,0]+lag)%D
    return n,l


def process(seed):
    train = SPLITS[seed]=='train'
    path = source(seed,'fresh')
    _,base = read(path)
    rng = np.random.default_rng([seed,595])
    explore = np.random.default_rng([seed,596])
    h = hidden(seed)
    rows,xs,scores = [],[],[]
    for k,z in zip(base['ids'],base['weights']):
        signal = profile(z)
        linear = policy.predict(signal,h,linear=True)
        full = policy.predict(signal,h)
        for rep in range(20):
            old,radius,seen,keep = draw(rng)
            coarse,lag = rng.integers(2,size=2)
            n = full if keep[0]<0 else policy.predict(signal,h,keep)
            n,l = distort(n,linear,coarse,lag)
            if n[seen,1].max()>0:
                continue
            req,x,risk = agent.plans(old,radius,seen,n,l)
            row = dict(index=k,rep=rep,requests=req,old=old.astype('i1'),radius=np.int8(radius),
                       keep=keep.astype('i1'),seen=np.packbits(seen),lag=np.int8(lag),coarse=np.int8(coarse))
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
    data.update(ids=base['ids'],weights=base['weights'])
    meta = dict(seed=seed,group='fresh',train=train,parent=filehash(path),original=filehash(ORIGINAL),
                initial=len(base['ids'])*20,silent=len(rows))
    return meta,data,np.stack(xs),np.array(scores)


def freeze(name,h,d,mode):
    path = A/'artifacts'/(name+'.zip')
    if mode=='fit':
        save(path,h,d)
    header,saved = read(path)
    assert h==header
    same(d,saved)
    print(name,len(d),filehash(path),flush=True)


def run(mode):
    old = read(ORIGINAL)[1]
    frozen = {'learned':{k:old['learned_'+k] for k in ('w','b','u','c')}}
    with ProcessPoolExecutor(5) as pool:
        x,y = [],[]
        for meta,d,features,_ in pool.map(process,[s for s in SPLITS if SPLITS[s]=='train']):
            freeze('train_'+str(meta['seed']),meta,d,mode)
            x.append(features)
            y.append(d['code']>0)
        x,y = np.concatenate(x),np.concatenate(y).astype(float)
        nets = {key:agent.fit(x,y,key=='shuffled',597) for key in ('learned','shuffled')}
        freeze('policy',dict(episodes=len(x)),{tag+'_'+key:v for tag,net in nets.items()
                                           for key,v in net.items()},mode)
        for meta,d,features,risk in pool.map(process,[s for s in SPLITS if SPLITS[s]=='test']):
            seed = meta['seed']
            args = features,d['requests'],risk
            d.update(agent.choose(*args,nets,np.random.default_rng([seed,598])))
            z = agent.choose(*args,frozen,np.random.default_rng([seed,598]))
            d.update({'zero_'+k:z[k] for k in ZERO+['learned_prob']})
            freeze('fresh_'+str(seed),meta,d,mode)


def evaluate(path):
    import score59 as sc
    sc.source = source
    sc.ARMS = sc.ARMS[:11]+['zero_'+k for k in ZERO]
    counts,rows = sc.evaluate(path)
    if rows:
        meta,d = read(path)
        for i,row in enumerate(rows):
            row.update(lag=d['lag'][i],coarse=d['coarse'][i])
    return counts,rows


def score():
    import score59 as sc
    import pandas as pd
    sc.OUT = A/'results'
    sc.ARMS = sc.ARMS[:11]+['zero_'+k for k in ZERO]
    files = sorted((A/'artifacts').glob('*_*.zip'))
    assert len(files)==24
    with ProcessPoolExecutor(5) as pool:
        output = list(pool.map(evaluate,files))
    counts = pd.DataFrame([c for c,r in output])
    counts.to_csv(sc.OUT/'cohort.csv',index=False)
    print(counts.groupby('group').sum().drop(columns='seed').to_string())
    df = pd.DataFrame([r for c,rows in output for r in rows])
    df.to_csv(sc.OUT/'cases.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    sc.summary(df)
    rows = []
    for (lag,coarse,label),group in df.groupby(['lag','coarse','label']):
        for tag in sc.ARMS:
            rows.append(dict(lag=lag,coarse=coarse,label=label,arm=tag,n=len(group),
                  hits=group[tag+'_hit'].sum(),lines=group.seed.nunique(),
                  confirmed=group.groupby('seed')[tag+'_hit'].mean().mean()))
    pd.DataFrame(rows).to_csv(sc.OUT/'distortions.csv',index=False)


if __name__=='__main__':
    assert sys.argv[1:] in (['fit'],['replay'],['score'])
    if sys.argv[1]=='score':
        score()
    else:
        run(sys.argv[1])
