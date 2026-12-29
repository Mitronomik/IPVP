"""Prespecified paired comparisons for the main lines of B47A."""
import numpy as np
import pandas as pd
from scipy.stats import t
from run47a import ROOT,PANEL,CONDITIONS,ARMS,T,read,restore,ag
from reference47 import expected

out = ROOT/'results'
records,tests,access = [],[],[]
for row in PANEL:
    seed = int(row['seed'])
    _,original = read(ROOT/f'artifacts/method_{seed}.zip')
    _,new = read(ROOT/f'artifacts/feedback_{seed}.zip')
    table = ag.lookup(restore(original))
    values = [expected(table,i)[0] for i in [True,False]]
    for panel,d in enumerate([original,new]):
        rel = np.arange(T)-d['cut'][:,None]
        pre = (rel>=-512)&(rel<0)
        post = (rel>=0)&(rel<1536)
        late = (rel>=1024)&post
        summary = {}
        for j,mode in enumerate(CONDITIONS):
            for i,arm in enumerate(ARMS):
                trace = new[f'trace{panel}'][i,j]
                method = trace%4
                forced = trace>=8
                working = method==d['live'][:,None]
                changed = (rel>=0)&(j!=0)
                if mode=='absent':
                    working &= ~changed
                a = np.where(method<2,method,np.where(working,2,3))
                v = np.where(changed,values[1][a],values[0][a])
                buy = trace//4%2
                use = buy*(d[f'k{int(j!=0)}']>=18)
                obs = use*(d[f'y{int(j!=0)}']/64.-.75)-buy*ag.PRICE-ag.COST[a]
                full = v+ag.COST[a]-ag.COST.sum() if arm=='full' else v
                rec = dict(panel=panel,seed=seed,mode=mode,arm=arm,
                    old_pre=(a[pre]==1).mean(),old_late=(a[late]==1).mean(),
                    skip_late=(a[late]==0).mean(),forced_late=forced[late].mean(),
                    donor_late=(a[late]==3).mean(),working_late=working[late].mean(),
                    free_late=(working & ~forced)[late].mean(),forced_post=forced[post].mean(),
                    post_value=v[post].mean(),post_paid=full[post].mean(),
                    late_value=v[late].mean(),post64=obs[post].mean())
                records.append(rec)
                if mode=='change':
                    summary[arm] = rec
                    if arm=='original':
                        access.append(dict(panel=panel,seed=seed,
                            skip_before=((method==0)&(rel<0)).any(1).sum(),
                            skip_to_end=((method==0)&(rel<1536)).any(1).sum(),
                            reached=(working&post).any(1).sum(),
                            sustained=(working[late].reshape(len(working),-1).mean(1)>=.7).sum()))
        x,y = summary['update'],summary['discard']
        delta = {k:x[k]-y[k] for k in ('free_late','post_value','post64','forced_post')}
        tests.append(dict(panel=panel,seed=seed,**delta,
                          passed=delta['free_late']>=.20 and delta['post_value']>0))
for k,rows in [('interventions',records),('criteriaA',tests),('access',access)]:
    pd.DataFrame(rows).to_csv(out/(k+'.csv'),index=False,float_format='%.10g')
a = pd.DataFrame(records)
print(a.groupby(['panel','mode','arm'])[['old_late','free_late','forced_post','skip_late',
                                       'post_value','post_paid','post64']].mean().round(6).to_string())
print(pd.DataFrame(access).drop(columns='seed').groupby('panel').sum())
intervals = []
for panel,g in pd.DataFrame(tests).groupby('panel'):
    print(panel,'passed',g.passed.sum(),'/13')
    for k in ['free_late','post_value','post64','forced_post']:
        mu = g[k].mean()
        r = g[k].sem()*t.ppf(.975,12)
        intervals.append(dict(panel=panel,metric=k,mean=mu,lo=mu-r,hi=mu+r))
print(pd.DataFrame(intervals).round(7))
pd.DataFrame(intervals).to_csv(out/'intervalsA.csv',index=False,float_format='%.10g')
