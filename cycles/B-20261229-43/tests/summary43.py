"""Recount decisions from the two raw archives without using the scoring module."""
from pathlib import Path
import sys
import pandas as pd
from scipy.stats import t
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run43 import ROOT,COHORT,read,np
df=pd.read_csv(ROOT/'results/policies.csv')
second=pd.read_csv(ROOT/'results/source.csv')
stats=[]
for row in COHORT:
    seed=row['seed']
    _,d=read(ROOT/f'artifacts/experience_{seed}.zip')
    _,a=read(ROOT/f'artifacts/source_{seed}.zip')
    r=df[(df.seed==int(seed))&(df.model=='full')&(df.price=='both')&(df.panel=='main')].iloc[0]
    result=d['main_full'][0]
    reward=np.where(result[:,:,4],d['main_final']/64,d['main_b'])
    paid=reward-result[:,:,2]*np.array([[.015],[.075]])
    stop=np.where(result[:,:,0]>=d['main_b'],d['main_final']/64,d['main_b'])
    assert abs(paid.mean()-r.actual)<1e-8 and abs(stop.mean()-r.actual_stop)<1e-8
    assert r.paid_n==result[:,:,2].sum()
    cases=second[(second.seed==int(seed))&(second.model=='full')&(second.subset=='all')]
    for j,case in enumerate(['4','12','48','192','copies']):
        trial=cases[cases.n==case].iloc[0]
        log=a['full'][j]
        assert abs(trial.wrong-log[~a['good'],4].mean())<1.e-7
        ref=(a['blocks'][5,:,2]+a['blocks'][5,:,3])/64
        actual=(a['blocks'][5,:,0]+a['blocks'][5,:,3])/64
        observed=ref+(actual-.04-ref)*log[:,4]-.008*log[:,2]
        assert abs(trial.observed-observed.mean())<1.e-7
    if row['group']=='main' and row['origin']=='16':
        stats.append([paid.mean()-stop.mean(),r.paid_n,r.good_n,r.bad_n])
x=np.asarray(stats)
m=x[:,0].mean()
w=x[:,0].std(ddof=1)*t.ppf(.975,len(x)-1)/np.sqrt(len(x))
print('Checked 24 lines, both archives')
print('Main paired realized minus immediate, mean and 95% interval',m,m-w,m+w)
print('Main number paid, worthwhile, wasteful',x[:,1:].sum(0))
