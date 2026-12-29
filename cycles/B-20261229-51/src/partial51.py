"""Registered B51A. Exact integration conditional on sampled visible histories."""
import numpy as np
import pandas as pd
from scipy.stats import betabinom,t as student
from run51 import ROOT,COHORT,read,ai,restore
from score51 import OUT,PRICE,panel,true_gain

SIZES = (4,8,16,24,32,48)
H,R = 512,4096


def rewards(n,nets,g,gt):
    # On a disagreement the old version uses the device and the new one skips.
    k = np.arange(n+1)
    j = np.arange(ai.M+1)
    law = betabinom.pmf(j[None,:],ai.M,k[:,None]+1,n-k[:,None]+1)
    np.testing.assert_allclose(law.sum(1),1.,atol=1e-12,rtol=0)
    def value(x,m):
        count = np.full_like(x,m)
        use = ai.rollback(nets[0],g,np.ones_like(x),np.zeros_like(x),x,count)
        cash = H*(gt[0]+(gt[1]-gt[0])*(x+1)/(m+2))
        return cash*use,np.maximum(0.,cash)
    base,opt = value(k,n)
    after,best = value(k[:,None]+j,n+ai.M)
    return base,opt,(law*after).sum(1)-PRICE-base,(law*best).sum(1)-PRICE-opt


def draw(seed,n):
    rng = np.random.default_rng([seed,514,n])
    ids = rng.random((R,12)).argsort(1)//4
    k = rng.integers(n+1,size=ids.shape)
    return ids,k


def evaluate(row,n,detail):
    seed = int(row['seed'])
    _,d = read(ROOT/f'artifacts/audit_{seed}.zip')
    nets,g,gt = restore(d),d['g'],true_gain(seed)
    ids,k = draw(seed,n)
    old,new = d['actions'][:,ids]
    conflict = old!=new
    shuffled = k.copy()
    shuffled[conflict] = np.roll(k[conflict].reshape(R,4),1,axis=1).ravel()
    def choose(x):
        return ai.purchase(nets,g,old,new,x,np.full_like(k,n),np.full_like(k,H))[0]
    buy = choose(k)
    swap = choose(shuffled)
    np.testing.assert_array_equal(buy.sum(1),swap.sum(1))
    base,opt,delta,best = rewards(n,nets,g,gt)
    def amounts(x):
        return np.where(conflict,x[k],-PRICE)
    def ceiling(a):
        return np.maximum(0.,np.sort(a,axis=1)[:,-ai.BUDGET:]).sum(1).mean()
    extra,ideal = amounts(delta),amounts(best)
    start = (base[k]*conflict).sum(1).mean()
    perfect = (opt[k]*conflict).sum(1).mean()
    gain = (extra*buy).sum(1).mean()
    shift = (extra*swap).sum(1).mean()
    random = (buy.sum(1)*(extra*conflict).sum(1)/4).mean()
    bound = ceiling(ideal)
    assert gain<=ceiling(extra)+1e-10 and start+ceiling(extra)<=perfect+bound+1e-10
    identity = dict(panel=panel(row),seed=seed,n=n)
    for i in range(n+1):
        ix = (k==i)&conflict
        detail.append(dict(**identity,k=i,cases=ix.sum(),rate=buy[ix].mean(),
                           learned_value=delta[i],optimal_value=best[i]))
    return dict(**identity,empty=start,net=start+gain,blocks=buy.sum()/R,
        valuable=(buy&(ideal>1e-12)).sum()/R,other=(buy&~conflict).sum()/R,
        gain=gain,random=random,swap=shift,vs_random=gain-random,vs_swap=gain-shift,
        best_selection=ceiling(extra),optimal_gain=bound,optimal_net=perfect+bound)


def main():
    detail = []
    df = pd.DataFrame([evaluate(row,n,detail) for row in COHORT for n in SIZES])
    df.to_csv(OUT/'partial.csv',index=False)
    pd.DataFrame(detail).to_csv(OUT/'by_count.csv.gz',index=False,
        compression=dict(method='gzip',mtime=0))
    a = df.groupby(['panel','seed'],as_index=False).mean(numeric_only=True).drop(columns='n')
    a['ratio'] = a.gain/a.optimal_gain
    a['precision'] = (a.valuable/a.blocks).fillna(0.)
    a['passed'] = ((a.gain>0)&(a.vs_random>0)&(a.vs_swap>0)&
                   (a.ratio>=.60)&(a.precision>=.75)).astype(int)
    a.to_csv(OUT/'partial_lines.csv',index=False)
    intervals = []
    for group,frame in a.groupby('panel'):
        for name,x in frame.drop(columns=['seed','panel','passed']).items():
            avg = x.mean()
            w = x.sem()*student.ppf(.975,len(x)-1)
            intervals.append(dict(panel=group,metric=name,n=len(x),mean=avg,lower=avg-w,upper=avg+w))
    pd.DataFrame(intervals).to_csv(OUT/'partial_intervals.csv',index=False)
    print(a.groupby('panel').passed.sum())
    print(df.query("panel=='main16'").groupby('n').mean(numeric_only=True).drop(columns='seed').round(6).to_string())


if __name__=='__main__':
    main()
