"""Exploratory paired timing and cost decomposition after the primary analysis."""
import pandas as pd
from train77 import np,OUT,RUNS,STORE,read,T,N,L
from decide77 import SCENES,PAIR,INITIAL
timing = pd.read_csv(OUT/'timing.csv')
rng = np.random.default_rng(7705)
ix = rng.integers(L,size=(10000,L))
intervals,rows,choices = [],[],{}


def contrast(scene,metric,raw):
    x = raw.reshape(L,2).mean(1)
    lo,hi = np.quantile(x[ix].mean(1),[.025,.975])
    intervals.append(dict(scene=scene,metric=metric,mean=x.mean(),low=lo,high=hi))


for name in SCENES:
    meta,d = read(STORE/f'{name}.zip')
    best = d['a'][meta['names'].index('oracle')]
    loss = d['loss'].sum(-1)
    for tag in ('net','old','rule'):
        ids = [meta['names'].index(tag+str(k)) for k in RUNS] if tag!='rule' else [meta['names'].index(tag)]
        a = d['a'][ids]
        choices[name,tag] = a
        correct = a==best
        start = dict(brief=42,short=38,long=48,late=44,early=30).get(name,36)
        rate = correct[:,start:].mean((0,2))
        seq = np.flatnonzero((rate[2:]>=.6)&(rate[1:-1]>=.6)&(rate[:-2]>=.6))
        rows.append(dict(scene=name,tag=tag,start=start+1,first6=rate[:6].mean(),
            last8=rate[-8:].mean(),first_three_above_60=int(seq[0])+1 if len(seq) else None,
            post_loss=loss[ids,42:].mean()))
    for comp,ids in [('old',slice(8,16)),('rule',[meta['names'].index('rule')])]:
        diff = loss[:8]-loss[ids]
        for label,j,k in [('full',0,64),('shared',36,42),('post',42,64),('end',56,64)]:
            contrast(name,'loss_vs_'+comp+'_'+label,diff[:,j:k].mean((0,1)))
    if name in PAIR:
        for tag in ('net','old','rule'):
            a = choices[name,tag]
            target = np.where(a>=2,2,0)==np.where(best>=2,2,0)
            for label,j,k in [('first',42,48),('mid',48,56),('end',56,64)]:
                contrast(name,tag+'_source_'+label,target[:,j:k].mean((0,1)))
                contrast(name,tag+'_optimal_'+label,(a[:,j:k]==best[j:k]).mean((0,1)))
speed = pd.DataFrame(rows)
speed.to_csv(OUT/'speed.csv',index=False)
print(speed.round(5).to_string(index=False))
paths = []
for tag in ('net','old','rule'):
    a = choices['return',tag]
    b = choices['brief',tag]
    assert (a[:,:43]==b[:,:43]).all()
    for t in range(64):
        paths.append(dict(tag=tag,step=t+1,distinct=(a[:,t]!=b[:,t]).mean(),
            restored=(a[:,t]==INITIAL+2).mean(),temporary=(b[:,t]==INITIAL+2).mean(),
            no_return=(choices['never',tag][:,t]==INITIAL+2).mean()))
    contrast('return',tag+'_shared_above_never',((a[:,36:42]==INITIAL+2).astype(float)-
                (choices['never',tag][:,36:42]==INITIAL+2)).mean((0,1)))
paths = pd.DataFrame(paths)
paths['gap'] = paths.restored-paths.temporary
paths.to_csv(OUT/'divergence.csv',index=False)
print(paths.query("tag=='net' and step>=37 and step<=54").round(5).to_string(index=False))
stats = pd.DataFrame(intervals)
stats.to_csv(OUT/'intervals.csv',index=False)
print(stats[stats.scene.isin(PAIR)&stats.metric.str.contains('loss_vs_old|shared_above|net_source_end')].round(5).to_string(index=False))
s = pd.read_csv(OUT/'summary.csv')
m = s[s.scene.isin(PAIR)&(s.window=='post')].groupby('tag')[['loss','expected','correct']].mean()
m.to_csv(OUT/'mixture.csv')
print(m.round(6))
print('All trials with learned weights only, mean across steps 43-64 on primary pair')
print('reduction relative to freeze',1-m.loc['net','loss']/m.loc['freeze','loss'])
print('reduction relative to old',1-m.loc['net','loss']/m.loc['old','loss'])
