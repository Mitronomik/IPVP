"""External evaluation after freezing all actions."""
import pandas as pd
from scipy.stats import t as student
from run58 import ROOT,B57,COHORT,profile,test,hidden,policy,D,read,np,a,ProcessPoolExecutor

OUT = ROOT/'results'
ACTIONS = ['range','search','forecast','stop']
ARMS = ['learned','shuffled','greedy','random',*ACTIONS]
PRIOR = pd.read_csv(B57/'A/results/misses.csv').set_index(['seed','index'])


def fault(z):
    bad = []
    for m in range(8,65):
        pair = a.masks(z,m)
        if not pair.any(1).all() or pair.all(0).any():
            bad.append(m)
    return bad


def classify(bad,z,old,radius,seen,n):
    if not bad:
        return 'clean'
    assert len(bad)==1
    m, = bad
    i, = np.flatnonzero(D==m)
    accurate = n[i,1]>0 and test(z,m,int(n[i,0]))[0]>0
    if seen[i]:
        assert not accurate
        return 'forecast'
    prefix = 'range' if abs(old-m).min()>radius else 'search'
    return prefix if accurate else 'mixed_'+prefix


def check(z,old,radius,seen,k,m,j):
    if m<0:
        return [-1,-1.,-1.,-1]
    near = min(abs(old-m))<=radius
    assert (not near,near and m not in D[seen],m in D[seen])[k]
    limit = 56 if k==0 else radius
    p = policy.actuator(old,m,limit)
    lengths = policy.generate(p,old,limit)
    assert len(set(lengths))==21 and m in lengths and set(lengths)<=set(D)
    assert max(abs(old-lengths))<=limit
    code,res = test(z,m,j)
    return [code,*res[-1],old[np.argmin(abs(old-m))]]


def evaluate(file):
    meta,d = read(file)
    seed = meta['seed']
    hist = meta['archive']
    split = 'archive' if hist else COHORT[seed]
    weight = dict(zip(d['ids'],d['weights']))
    bad = {k:fault(w) for k,w in weight.items()}
    if not hist:
        assert max(map(len,bad.values()))<=1
    flags = d['silent']
    counts = dict(split=split,seed=seed,weights=len(weight),damaged=sum(bool(b) for b in bad.values()),
                  episodes=len(flags),silent=flags.sum(),excluded=(~flags).sum())
    if meta['train']:
        counts.update(explored_hits=d['feedback'][flags].sum())
        return counts,[]
    rows = []
    for i in np.flatnonzero(flags):
        k = d['index'][i]
        z = weight[k]
        seen = np.unpackbits(d['seen'][i])[:len(D)].astype(bool)
        old,radius,keep = d['old'][i],d['radius'][i],d['keep'][i]
        n = policy.predict(profile(z),hidden(seed),None if keep[0]<0 else keep)
        assert n[seen,1].max()<=0
        if hist:
            cause = PRIOR.loc[(seed,k),'reason'] if bad[k] else 'clean'
        else:
            cause = classify(bad[k],z,old,radius,seen,n)
        row = dict(split=split,seed=seed,index=k,rep=d['rep'][i],radius=radius,
                   reduced=int(keep[0]>=0),sizes=' '.join(map(str,bad[k])),cause=cause)
        hits = []
        for j,(m,pos) in enumerate(d['requests'][i]):
            result = check(z,old,radius,seen,j,m,pos)
            hits.append(int(result[0]>0))
            for col,val in zip(('m','j','code','d','v','src'),[m,pos,*result]):
                row[ACTIONS[j]+'_'+col] = val
        row['possible'] = max(hits)
        hits.append(0)
        for tag in ARMS:
            action = ACTIONS.index(tag) if tag in ACTIONS else int(d[tag][i])
            if action!=3 and d['requests'][i,action,0]<0:
                assert tag in ACTIONS
                action = 3
            row[tag+'_action'] = ACTIONS[action]
            row[tag+'_hit'] = hits[action]
        rows.append(row)
    return counts,rows


def summary(df):
    pure = ACTIONS[:3]
    records = []
    for (split,seed),line in df.groupby(['split','seed']):
        for cause,part in [('all',line),*line.groupby('cause')]:
            for tag in ARMS:
                hit = part[tag+'_hit']
                action = part[tag+'_action']
                correct = (action==('stop' if cause=='clean' else cause))
                records.append(dict(split=split,seed=seed,cause=cause,arm=tag,n=len(part),
                       correct=correct.mean() if cause in pure+['clean'] else np.nan,
                       hit=hit.mean(),calls=(action!='stop').mean(),possible=part.possible.mean(),
                       utility=hit.mean()-policy.COST*(action!='stop').mean()))
    lines = pd.DataFrame(records)
    lines.to_csv(OUT/'lines.csv',index=False)
    means = lines.groupby(['split','cause','arm']).agg(lines=('seed','size'),cases=('n','sum'),
                    **{k:(k,'mean') for k in ['correct','hit','calls','possible','utility']}).reset_index()
    means.to_csv(OUT/'summary.csv',index=False)
    diff = []
    for split,group in lines.query("cause=='all'").groupby('split'):
        t = group.pivot(index='seed',columns='arm',values='utility')
        for tag in ARMS[1:]:
            delta = t.learned-t[tag]
            w = delta.sem()*student.ppf(.975,len(delta)-1)
            diff.append(dict(split=split,control=tag,lines=len(delta),delta=delta.mean(),
                             lower=delta.mean()-w,upper=delta.mean()+w))
    ci = pd.DataFrame(diff)
    ci.to_csv(OUT/'paired.csv',index=False)
    print(means.query("arm=='learned' or cause=='all'").round(5).to_string(index=False))
    print(ci.round(5).to_string(index=False))
    main = means.query("split=='test' and arm=='learned'").set_index('cause')
    ok = all(k in main.index and main.loc[k,'lines']>=3 and main.loc[k,'correct']>=.7
             and main.loc[k,'hit']>=.6 for k in pure) and main.loc['clean','calls']<=.1
    print('Primary criteria',ok)
    for split,part in df.groupby('split'):
        print(split,pd.crosstab(part.cause,part.learned_action).to_string())
        print(part.groupby('cause')[['possible','learned_hit','greedy_hit']].sum().to_string())


if __name__=='__main__':
    files = sorted((ROOT/'artifacts').glob('*_*.zip'))
    assert len(files)==35
    with ProcessPoolExecutor(5) as pool:
        output = list(pool.map(evaluate,files))
    counts = pd.DataFrame([c for c,r in output])
    counts.to_csv(OUT/'cohort.csv',index=False)
    print(counts.groupby('split').sum().drop(columns='seed').to_string())
    df = pd.DataFrame([row for c,rows in output for row in rows])
    df.to_csv(OUT/'cases.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    df.query("split=='archive' and cause!='clean'").to_csv(OUT/'seven.csv',index=False)
    summary(df)
