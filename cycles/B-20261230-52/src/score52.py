"""Frozen out-of-sample comparison. Only this stage sees the conditional law."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run52 import (ROOT,COHORT,KNOWN,NOVEL,TRAIN,VALID,TEST,learn,ai,read,generate,
                   parent,unpack,dictionary,digest)
from score51 import true_gain,panel
from partial51 import rewards,PRICE,H

OUT = ROOT/'results'
PRICES = (.008,.016,.032)
assert PRICE==learn.PRICE and H==learn.H


def decisions(d,n,nets,g,actions,ids,k,price):
    table = dictionary(n,nets,g,actions)
    x = table[ids,k]
    gross = x[:,:,4]
    rank = np.argsort(np.argsort(-gross,axis=1,kind='stable'),axis=1)
    paid = (rank<ai.BUDGET)&(gross>price)
    masks = dict(parent=paid,stop=np.zeros_like(paid))
    for tag in ('learned','shuffle'):
        model = unpack(d,tag)
        alt = learn.estimate(model,table.reshape(-1,5)).reshape(table.shape[:2])
        masks[tag] = paid&(alt[ids,k]>price) if d[tag+'_validation'][-1] else paid
    masks['size'] = paid&(x[:,:,1]<=d['cutoffs'][0])
    masks['margin'] = paid&(x[:,:,3]<=d['cutoffs'][1])
    masks['simple'] = masks[['size','margin'][int(d['simple_scores'].argmax())]]
    return masks


def realized(n,nets,g,gt,actions,ids,k,ans,fut,paid):
    old,new = actions[:,ids[paid]]
    def use(x,m):
        back = ai.rollback(nets[0],g,old,new,x,np.full_like(x,m))
        return np.where(back,old,new)
    effect = np.zeros_like(ids,dtype=float)
    effect[paid] = (use(k[paid]+ans[paid],n+ai.M)-use(k[paid],n))*(H*gt[0]+fut[paid]*(gt[1]-gt[0]))
    return effect


def evaluate(n,price,case,masks,extra,sample,records,ids,k,ans,fut):
    paid,policy = masks['parent'],masks['learned']
    assert all(not (a&~paid).any() for a in masks.values())
    assert (paid.sum(1)<=2).all()
    gross = extra-price
    pos = np.maximum(0,gross)
    best = np.sort(pos,axis=1)[:,-ai.BUDGET:].sum(1)
    bound = (pos*paid).sum(1)
    empty = (bound==0)&paid.any(1)
    no_buy = ~policy.any(1)
    # Exact expectation under uniform thinning at the same per-episode count.
    rate = policy.sum(1)/np.maximum(1,paid.sum(1))
    records['tapes'].append(dict(**case,n=n,price=price,
        sha=digest(ids,k,ans,fut).tobytes().hex(),
        decisions=digest(*(np.packbits(a) for a in masks.values())).tobytes().hex()))
    for name,mask in [*masks.items(),('random',paid*rate[:,None])]:
        bought = mask.sum(1)
        value = (mask*gross).sum(1)
        assert np.all(value<=bound+1e-12) and np.all(bound<=best+1e-12)
        records['outcomes'].append(dict(**case,n=n,price=price,policy=name,
            gain=value.mean(),realized=((sample-price)*mask).sum(1).mean(),
            blocks=bought.mean(),cost=price*bought.mean(),unused=2-bought.mean(),
            kept=(mask*pos).sum(1).mean(),wasted=(-np.minimum(gross,0)*mask).sum(1).mean(),
            ceiling=bound.mean(),free=best.mean(),all_bad=int(empty.sum()),
            skip_bad=int((empty&no_buy).sum()) if name=='learned' else None))


def analyze(row,records):
    seed = int(row['seed'])
    nets,g,actions,base = parent(seed)
    h,d = read(ROOT/f'artifacts/spending_{seed}.zip')
    assert h['base']==base and actions.tolist()==[[1,0,1],[0,0,1]]
    gt = true_gain(seed)
    ident = dict(panel=panel(row),seed=seed)
    for tag in ('learned','shuffle'):
        for split in ('validation','control'):
            v = d[tag+'_'+split]
            records['adoption'].append(dict(**ident,tag=tag,split=split,
                bias=v[0],bias_se=v[1],gain=v[2],gain_se=v[3],adopt=int(v[4]),
                size_limit=d['cutoffs'][0],margin_limit=d['cutoffs'][1],
                simple=['size','margin'][int(d['simple_scores'].argmax())],
                fit_paid=d['records'][0],validation_paid=d['records'][1],
                control_paid=d['records'][2]))
    for group,sizes,prices in [('known',KNOWN,[PRICE]),('novel',NOVEL,PRICES),('zero',[0],[PRICE])]:
        for n in sizes:
            ids,k,ans,fut = generate(seed,524,n,TEST)
            delta = rewards(n,nets,g,gt)[2]+PRICE
            extra = np.where(ids==0,delta[k],0.)
            pre = decisions(d,n,nets,g,actions,ids,k,min(prices))
            sample = realized(n,nets,g,gt,actions,ids,k,ans,fut,pre['parent'])
            for price in prices:
                masks = decisions(d,n,nets,g,actions,ids,k,price)
                assert not (masks['parent']&~pre['parent']).any()
                evaluate(n,price,dict(**ident,group=group),masks,extra,sample,records,ids,k,ans,fut)


def summarize(df,adopt):
    stats = []
    for (p,s,group,price),part in df.groupby(['panel','seed','group','price']):
        mean = part.groupby('policy').mean(numeric_only=True)
        a = mean.loc['learned']
        old = mean.loc['parent']
        counts = part.loc[part.policy=='learned',['skip_bad','all_bad']].sum()
        stats.append(dict(panel=p,seed=s,group=group,price=price,**mean.gain.to_dict(),
            observed=a.realized,blocks=a.blocks,base_blocks=old.blocks,saved=old.cost-a.cost,
            saving=1-a.cost/old.cost,retained=a.kept/a.ceiling,ideal=a.ceiling,
            ratio=a.gain/a.ceiling,free=a.free,bad_cases=counts.all_bad,
            abstain=counts.skip_bad/counts.all_bad if counts.all_bad else np.nan,
            vs_parent=a.gain-old.gain,vs_shuffle=a.gain-mean.loc['shuffle','gain'],
            vs_random=a.gain-mean.loc['random','gain'],vs_simple=a.gain-mean.loc['simple','gain']))
    summary = pd.DataFrame(stats)
    lines = []
    for (p,s),part in summary.groupby(['panel','seed']):
        a = adopt[(adopt.seed==s)&(adopt.tag=='learned')].set_index('split')
        known = part[part.group=='known'].iloc[0]
        zero = part[part.group=='zero'].iloc[0]
        cheap,mid,high = [part[(part.group=='novel')&(part.price==b)].iloc[0] for b in PRICES]
        mature = df[(df.seed==s)&(df.group=='known')&(df.n>=24)&(df.policy=='learned')].gain.mean()
        flags = dict(adoption=a.loc['validation','adopt']==1 and a.loc['control','adopt']==0 and
                     zero.learned>=.9*zero.parent,
            economy=known.saving>=.25 and known.retained>=.8 and known.learned>max(0,known.parent) and mature>=0,
            transfer=mid.learned>max(0,mid.parent,mid.random,mid.shuffle) and mid.ratio>=.75,
            prices=cheap.learned>max(0,cheap.parent) and high.learned>max(0,high.parent) and
                   cheap.blocks>0 and high.blocks<=.8*cheap.blocks and high.abstain>=.70)
        rows = a.loc['validation']
        cost = (rows.fit_paid+rows.validation_paid)*PRICE
        lines.append(dict(panel=p,seed=s,**{k:int(v) for k,v in flags.items()},
            passed=int(all(flags.values())),beats_simple=int(mid.vs_simple>0),mature=mature,
            gross_training_cost=cost,recovery=cost/mid.saved if mid.saved>0 else np.nan,
            payback=cost/mid.vs_parent if mid.vs_parent>0 else np.nan))
    return summary,pd.DataFrame(lines)


def main():
    records = dict(outcomes=[],adoption=[],tapes=[])
    for row in COHORT:
        analyze(row,records)
    for key,rows in records.items():
        df = pd.DataFrame(rows)
        if key=='outcomes':
            df.to_csv(OUT/'outcomes.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        else:
            df.to_csv(OUT/(key+'.csv'),index=False)
    summary,gates = summarize(pd.DataFrame(records['outcomes']),pd.DataFrame(records['adoption']))
    summary.to_csv(OUT/'lines.csv',index=False)
    gates.to_csv(OUT/'gates.csv',index=False)
    ci = []
    for (p,group,b),frame in summary.groupby(['panel','group','price']):
        for name,x in frame.drop(columns=['seed','panel','group','price']).items():
            if x.isna().all():
                continue
            x = x.dropna()
            avg = x.mean()
            w = x.sem()*student.ppf(.975,len(x)-1)
            ci.append(dict(panel=p,group=group,price=b,metric=name,n=len(x),mean=avg,lower=avg-w,upper=avg+w))
    pd.DataFrame(ci).to_csv(OUT/'intervals.csv',index=False)
    print(gates.groupby('panel')[['adoption','economy','transfer','prices','passed','beats_simple']].sum().to_string())


if __name__=='__main__':
    main()
