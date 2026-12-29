"""Registered scoring and metrics for all streams and lines."""
import numpy as np
import pandas as pd
from scipy.stats import t
from run47 import ROOT,ag,read,COHORT,MODES,S,T,restore
from reference47 import G,expected,stats

OUT = ROOT/'results'
records,tests,curves,conditional,per_stream = [],[],[],[],[]


def analyze(row):
    _,d = read(ROOT/f"artifacts/method_{row['seed']}.zip")
    key = dict(panel='pilot' if row['group']=='pilot' else row['origin'],seed=row['seed'])
    table = ag.lookup(restore(d))
    dt = np.arange(T)-d['cut'][:,None]
    before = (dt>=-512)&(dt<0)
    late = (dt>=1024)&(dt<1536)
    post = (dt>=0)&(dt<1536)
    values = {}
    for mode in MODES:
        obs = stats(d,mode,table)
        for period,mask in [('pre',before),('late',late),('post',post)]:
            for k,x in obs.items():
                values[f'{mode}_{period}_{k}'] = x[mask].mean()
        for start in range(-1024,1536,64):
            mask = (dt>=start)&(dt<start+64)
            assert mask.sum()==S*64
            curves.append(dict(**key,mode=mode,begin=start,end=start+64,
                               **{k:x[mask].mean() for k,x in obs.items()}))
        if mode=='change':
            for j in (2,3):
                values[f'pos{j}'] = obs['working'][late & (d['live']==j)[:,None]].mean()
            success = []
            for i in range(S):
                u = obs['old'][i,before[i]].mean()
                v = obs['working'][i,late[i]].mean()
                success.append(u>=.70 and v>=.70)
                hits = np.flatnonzero(obs['working'][i,post[i]])
                per_stream.append(dict(**key,stream=i,cut=d['cut'][i],live=d['live'][i],
                    old_pre=u,working_late=v,old_late=obs['old'][i,late[i]].mean(),
                    first_working=(int(hits[0])+1 if len(hits) else -1),passed=success[-1]))
            values['streams'] = sum(success)
    for stable in (True,False):
        v,b = expected(table,stable)
        for i,k in enumerate(['skip','old','working','donor']):
            conditional.append(dict(**key,stable=stable,method=k,value=v[i],buy8=b[0,i],buy32=b[1,i]))
    z = values
    z.update(always_old=v[1],always_skip=max(G.mean(),0),random_new=v[2:].mean(),always_working=v[2],
             feedback=z['restored_late_old']-z['change_late_old'],
             substitution=z['change_late_value']-z['change_late_replaced'],
             vs_old_post=z['change_post_value']-v[1])
    for name in ['always_old','always_skip','random_new','always_working']:
        z['vs_'+name] = z['change_late_value']-z[name]
    gate = dict(before=z['change_pre_old']>=.80,stable=z['stable_late_old']>=.80,
        abandon=z['change_late_old']<=.20,new=z['change_late_working']>=.70,
        reject=z['change_late_donor']<=.15,positions=min(z['pos2'],z['pos3'])>=.60,
        individual=z['streams']>=12,feedback=z['feedback']>=.50,
        replacement=z['substitution']>=.0015,beats_old=z['vs_always_old']>0,
        beats_skip=z['vs_always_skip']>0,beats_random=z['vs_random_new']>0,
        whole=z['vs_old_post']>0)
    tests.append(dict(**key,**gate,passed=all(gate.values())))
    records.append(dict(**key,**z))


for row in COHORT:
    analyze(row)
for name,rows in [('outcomes',records),('criteria',tests),('timeline',curves),
                  ('streams',per_stream),('baselines',conditional)]:
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
intervals = []
for panel,part in pd.DataFrame(records).groupby('panel'):
    for k in part.columns.difference(['panel','seed']):
        x = part[k].astype(float)
        radius = t.ppf(.975,len(x)-1)*x.sem()
        intervals.append(dict(panel=panel,metric=k,n=len(x),mean=x.mean(),
                              lo=x.mean()-radius,hi=x.mean()+radius))
pd.DataFrame(intervals).to_csv(OUT/'intervals.csv',index=False,float_format='%.10g')
print(pd.DataFrame(tests).drop(columns='seed').groupby('panel').sum().T)
main = pd.DataFrame(records).query("panel=='16'").mean(numeric_only=True)
print(main[[k for k in main.index if k.startswith(('change_late','change_pre_old','stable_late_old',
             'absent_late','change_post_value','pos','always','vs_','feedback','streams','substitution'))]].to_string())
