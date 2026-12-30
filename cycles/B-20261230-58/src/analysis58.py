"""Descriptive analysis after evaluation. No retraining or changes of policy."""
import pandas as pd
import numpy as np
from pathlib import Path
from itertools import combinations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
causes = ['range','search','forecast']
stats,pairs = [],[]
for name,folder in [('58',ROOT),('58A',ROOT/'A')]:
    df = pd.read_csv(folder/'results/cases.csv.gz').query("split=='test'")
    for label,group in [('pure',df.cause.isin(causes)),('mixed',df.cause.str.startswith('mixed')),
                        ('clean',df.cause=='clean')]+[(c,df.cause==c) for c in causes]:
        d = df[group]
        stats.append(dict(series=name,group=label,n=len(d),possible=d.possible.sum(),
                      attempts=(d.learned_action!='stop').sum(),confirmed=d.learned_hit.sum(),
                      greedy=d.greedy_hit.sum(),greedy_attempts=(d.greedy_action!='stop').sum(),
                      no_plan=(d.possible==0).sum(),missed_plan=(d.possible-d.learned_hit).sum()))
    for (seed,idx),d in df.groupby(['seed','index']):
        for a,b in combinations(causes,2):
            u,v = d[d.cause==a],d[d.cause==b]
            if len(u) and len(v):
                pairs.append(dict(series=name,seed=seed,index=idx,left=a,right=b,
                     combinations=len(u)*len(v),
                     both_correct=(u.learned_action==a).mean()*(v.learned_action==b).mean(),
                     both_hit=u.learned_hit.mean()*v.learned_hit.mean()))
s = pd.DataFrame(stats)
s.to_csv(ROOT/'results/counts.csv',index=False)
p = pd.DataFrame(pairs)
p.to_csv(ROOT/'results/matched.csv',index=False)
print(s.to_string(index=False))
print(p.groupby(['series','left','right']).agg(weights=('index','size'),
      lines=('seed','nunique'),correct=('both_correct','mean'),hit=('both_hit','mean')).to_string())

ink,green,gold,gray = '#16344A','#087568','#E59C33','#D4DFE6'
fig,axes = plt.subplots(1,2,figsize=(12,5.3))
fig.subplots_adjust(left=.18,right=.967,bottom=.22,top=.72,wspace=.22)
fig.text(.04,.9,'Как часто одной попытки хватало для подтверждения ошибки',
         size=18,weight='bold',color=ink)
fig.text(.04,.825,'Доли по эпизодам. В каждой строке показано число подтверждений из всех случаев.',color=ink,size=12)
for ax,series,title in zip(axes,['58','58A'],['№ 58  ·  Основной опыт','№ 58А  ·  Без длины 8']):
    ax.set_title(title,loc='left',size=13,color=ink,weight='bold',pad=10)
    d = s[s.series==series].set_index('group').loc[causes+['mixed']]
    x = np.arange(4)
    start = np.zeros(4)
    for k,color in zip(['confirmed','missed_plan','no_plan'],[green,gold,gray]):
        v = (d[k]/d.n).values
        ax.barh(x,v,.59,left=start,color=color)
        start += v
    for i,r in enumerate(d.itertuples()):
        ax.text(1.02,i,f'{r.confirmed} / {r.n}',ha='left',va='center',color=ink,size=11)
    ax.set_xlim(0,1.31)
    ax.set_yticks(x,['Предел инструмента','Недостаток поиска','Ошибка модели','Сочетание причин'] if series=='58' else ['']*4)
    ax.invert_yaxis()
    ax.set_xticks([0,.5,1],['0','50%','100%'])
    ax.tick_params(length=0,pad=7,labelcolor=ink,labelsize=11)
    ax.spines[:].set_visible(False)
for x,c,t in zip([.05,.29,.60],[green,gold,gray],['Ошибка подтверждена','Подходящий план пропущен','Среди планов нет подходящего']):
    fig.text(x,.058,'■',color=c,size=18)
    fig.text(x+.024,.06,t,color=ink,size=11)
fig.savefig(ROOT/'results/outcomes.png',dpi=145)
