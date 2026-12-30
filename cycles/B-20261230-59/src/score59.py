"""External counterfactual evaluation after decisions are fixed."""
import pandas as pd
from scipy.stats import t as student
from run59 import (ROOT,B58,source,read,agent,policy,D,test,ProcessPoolExecutor,np,filehash)
from score58 import fault

OUT = ROOT/'results'
ARMS = ['learned','single','reverse','force_first','force_last','only_first',
        'only_last','greedy','shuffled','random','stop']
PLANS = (*agent.NAMES[:7],'R2','S2','M2')


def controls(old,radius,seen,req):
    for k,(m,j) in enumerate(req):
        if m<0:
            continue
        a = agent.AREA[k]
        near = abs(old-m).min()<=radius
        assert (not near,near and m not in seen,m in seen)[a]
        assert 0<=j<m
        limit = 56 if a==0 else radius
        w = policy.actuator(old,m,limit)
        new = policy.generate(w,old,limit)
        assert len(set(new))==21 and m in new and set(new)<=set(D)
        assert abs(new-old).max()<=limit


def evaluate(file):
    meta,d = read(file)
    seed,g = meta['seed'],meta['group']
    path = source(seed,g)
    assert meta['parent']==filehash(path)
    fresh = g=='fresh'
    base = d if fresh else read(path)[1]
    weight = dict(zip(base['ids'],base['weights']))
    bad = {k:fault(w) for k,w in weight.items()}
    assert max(map(len,bad.values()))<=1
    counts = dict(group='train' if meta['train'] else g,seed=seed,weights=len(weight),
                  broken=sum(bool(b) for b in bad.values()),initial=meta['initial'],silent=meta['silent'])
    if meta['train']:
        counts['train_hits'] = int((d['code']>0).sum())
        return counts,[]
    if not fresh:
        prior = B58/('A' if g=='B58A' else '')/'results/cases.csv.gz'
        orig = pd.read_csv(prior).query("split=='test' and seed==@seed").set_index(['index','rep'])
        assert len(orig)==len(d['rep'])
        ix = np.flatnonzero(base['silent'])
    rows,cache = [],{}
    for i,(k,rep,req) in enumerate(zip(d['index'],d['rep'],d['requests'])):
        r = i if fresh else ix[i]
        old,radius,seen = base['old'][r],int(base['radius'][r]),set(D[np.unpackbits(base['seen'][r])[:len(D)].astype(bool)])
        controls(old,radius,seen,req)
        codes = []
        for m,j in req:
            if m<0:
                codes.append(-1)
            else:
                key = k,m,j
                if key not in cache:
                    cache[key] = test(weight[k],m,j)[0]
                codes.append(cache[key])
        hit = np.array(codes)>0
        if not fresh:
            prev = orig.loc[(k,rep)]
            assert codes[:3]==[prev[tag+'_code'] for tag in ('range','search','forecast')]
            assert hit[:3].any()==bool(prev.possible)
        single,pair = hit[:3].any(),hit[3:7].any()
        first,last = hit[[3,5]].any(),hit[[4,6]].any()
        label = ('clean' if not bad[k] else 'solo' if single else 'blocked' if not pair
                 else 'both' if first and last else 'first' if first else 'last')
        assert bad[k] or not hit.any()
        record = dict(group=g,seed=seed,index=k,rep=rep,m=bad[k][0] if bad[k] else -1,
                      label=label,runner=int(hit[7:].any()),
                      known=int(not fresh and prev.cause.startswith('mixed') and not prev.possible))
        record.update(dict(zip(PLANS,codes)))
        for arm in ARMS:
            j = d[arm][i]
            assert j==7 or codes[j]>=0
            record[arm] = int(j)
            record[arm+'_hit'] = int(j<7 and hit[j])
        rows.append(record)
    return counts,rows


def summary(df):
    rows = []
    for (group,seed),part in df.groupby(['group','seed']):
        masks = {s:part.label==s for s in ('clean','solo','blocked','first','last','both')}
        masks['all'] = np.ones(len(part),bool)
        masks['ordered'] = masks['first']|masks['last']
        masks['pair'] = masks['ordered']|masks['both']
        masks['strict'] = masks['pair']&(part.runner==0)
        masks['known'] = part.known==1
        masks['fault'] = ~masks['clean']
        for key,mask in masks.items():
            block = part[mask]
            if block.empty:
                continue
            for arm in ARMS:
                j = block[arm].to_numpy()
                hit = block[arm+'_hit'].to_numpy()
                cost = agent.PRICE[j]
                rows.append(dict(group=group,seed=seed,subset=key,arm=arm,n=len(j),
                       calls=(j<7).mean(),pairs=((j>=3)&(j<7)).mean(),hits=hit.sum(),
                       confirmed=hit.mean(),cost=cost.mean(),utility=(hit-cost).mean()))
    line = pd.DataFrame(rows)
    line.to_csv(OUT/'lines.csv',index=False)
    mean = line.groupby(['group','subset','arm']).agg(lines=('seed','size'),cases=('n','sum'),
             hits=('hits','sum'),**{k:(k,'mean') for k in ('calls','pairs','confirmed','cost','utility')}).reset_index()
    mean.to_csv(OUT/'summary.csv',index=False)
    ci = []
    for (group,subset),sub in line.groupby(['group','subset']):
        for metric in ('confirmed','utility'):
            t = sub.pivot(index='seed',columns='arm',values=metric)
            for tag in ARMS[1:]:
                diff = t.learned-t[tag]
                w = diff.sem()*student.ppf(.975,len(diff)-1) if len(diff)>1 else np.nan
                ci.append(dict(group=group,subset=subset,metric=metric,control=tag,lines=len(diff),
                               delta=diff.mean(),lower=diff.mean()-w,upper=diff.mean()+w))
    ci = pd.DataFrame(ci)
    ci.to_csv(OUT/'paired.csv',index=False)
    print(mean.query("arm=='learned' or (group=='fresh' and subset in ['all','ordered'])").round(5).to_string(index=False))
    primary = mean.query("group=='fresh' and arm=='learned'").set_index('subset')
    lower = ci.query("group=='fresh' and metric=='utility' and subset=='all' and control=='single'").lower.item()
    def enough(*keys):
        return all(k in primary.index and primary.loc[k,'lines']>=3 for k in keys)
    def rate(k):
        return primary.loc[k,'confirmed']
    def beat(arm):
        return rate('ordered')>mean.query("group=='fresh' and subset=='ordered' and arm==@arm").confirmed.item()
    identify = (enough('pair','solo','clean') and primary.loc['pair','pairs']>=.7
                and primary.loc['solo','pairs']<=.15 and primary.loc['clean','calls']<=.1)
    combine = enough('pair') and rate('pair')>=.6 and lower>0
    order = 'ordered' in primary.index and rate('ordered')>=.65 and beat('reverse')
    flexible = (bool(order and min(rate('first'),rate('last'))>=.6 and beat('only_first')
                     and beat('only_last')) if enough('first','last') else 'insufficient cases')
    print('identify',identify,'combine',combine,'single CI low',lower,'order',order,'flexible',flexible)
    print('Prior missed cases')
    print(pd.crosstab(df[df.known==1].group,df[df.known==1].label).to_string())


if __name__=='__main__':
    files = sorted((ROOT/'artifacts').glob('*_*.zip'))
    assert len(files)==46
    with ProcessPoolExecutor(5) as pool:
        output = list(pool.map(evaluate,files))
    counts = pd.DataFrame([c for c,r in output])
    counts.to_csv(OUT/'cohort.csv',index=False)
    print(counts.groupby('group').sum().drop(columns='seed').to_string())
    df = pd.DataFrame([r for c,rows in output for r in rows])
    assert df.query("known==1").groupby('group').size().to_dict()=={'B58':66,'B58A':191}
    df.to_csv(OUT/'cases.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    df.query("known==1").to_csv(OUT/'prior_misses.csv',index=False)
    summary(df)
