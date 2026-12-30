"""B52A test. Use B52's frozen test procedure and identical simple comparators."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run52 import ROOT,COHORT,KNOWN,NOVEL,TEST,read,parent,learn,unpack,dictionary,generate
from only52 import A,ARMS
from score52 import (OUT,PRICES,PRICE,decisions,evaluate,realized,rewards,panel,
                     true_gain,summarize)


def run(row,records):
    seed = int(row['seed'])
    nets,g,actions,base = parent(seed)
    h,d = read(A/f'artifacts/only_{seed}.zip')
    _,original = read(ROOT/f'artifacts/spending_{seed}.zip')
    assert h['base']==base and np.array_equal(d['records'],original['records'])
    # These are used only for the already frozen simple comparators.
    for key in ('cutoffs','simple_scores'):
        d[key] = original[key]
    ident = dict(panel=panel(row),seed=seed)
    for tag in ARMS:
        for split in ('validation','control'):
            v = d[tag+'_'+split]
            records['adoption'].append(dict(**ident,tag=tag,split=split,
                bias=v[0],bias_se=v[1],gain=v[2],gain_se=v[3],adopt=int(v[4]),
                fit_paid=d['records'][0],validation_paid=d['records'][1]))
    gt = true_gain(seed)
    for group,sizes,prices in [('known',KNOWN,[PRICE]),('novel',NOVEL,PRICES),('zero',[0],[PRICE])]:
        for n in sizes:
            ids,k,ans,fut = generate(seed,524,n,TEST)
            delta = rewards(n,nets,g,gt)[2]+PRICE
            extra = np.where(ids==0,delta[k],0.)
            pre = decisions(d,n,nets,g,actions,ids,k,min(prices))
            sample = realized(n,nets,g,gt,actions,ids,k,ans,fut,pre['parent'])
            table = dictionary(n,nets,g,actions)
            pred = learn.estimate(unpack(d,'reuse'),table.reshape(-1,5)).reshape(table.shape[:2])
            for price in prices:
                masks = decisions(d,n,nets,g,actions,ids,k,price)
                paid = masks['parent']
                masks['reuse'] = paid&(pred[ids,k]>price) if d['reuse_validation'][-1] else paid
                evaluate(n,price,dict(**ident,group=group),masks,extra,sample,records,ids,k,ans,fut)


def main():
    records = dict(outcomes=[],adoption=[],tapes=[])
    for row in COHORT:
        run(row,records)
    dest = A/'results'
    for key,rows in records.items():
        df = pd.DataFrame(rows)
        if key=='outcomes':
            df.to_csv(dest/'outcomes.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        else:
            df.to_csv(dest/(key+'.csv'),index=False)
    summary,gates = summarize(pd.DataFrame(records['outcomes']),pd.DataFrame(records['adoption']))
    old = pd.read_csv(OUT/'lines.csv')
    keys = ['panel','seed','group','price']
    summary = summary.merge(old[keys+['learned']].rename(columns={'learned':'full'}),on=keys,validate='1:1')
    summary['vs_full'] = summary.learned-summary.full
    summary['vs_reuse'] = summary.learned-summary.reuse
    test = summary.query("group=='novel' and price==.016").set_index('seed')
    gates['relative'] = gates.seed.map(test.learned/test.full)
    gates['passed_a'] = ((gates.passed==1)&(gates.relative>=.9)).astype(int)
    gates.to_csv(dest/'gates.csv',index=False)
    summary.to_csv(dest/'lines.csv',index=False)
    ci = []
    for (p,group,b),frame in summary.groupby(['panel','group','price']):
        for name,x in frame.drop(columns=keys).items():
            x = x.dropna()
            if x.empty:
                continue
            avg = x.mean()
            w = x.sem()*student.ppf(.975,len(x)-1)
            ci.append(dict(panel=p,group=group,price=b,metric=name,n=len(x),mean=avg,lower=avg-w,upper=avg+w))
    pd.DataFrame(ci).to_csv(dest/'intervals.csv',index=False)
    print(gates.groupby('panel')[['adoption','economy','transfer','prices','passed','passed_a']].sum().to_string())


if __name__=='__main__':
    main()
