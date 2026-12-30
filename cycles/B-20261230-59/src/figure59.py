"""Reproduce the episode-level comparison, separate from line means."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1]
df = pd.read_csv(root/'A/results/cases.csv.gz')
groups = ['first','last']
parts = [df[df.label==g] for g in groups]
tags = ['learned','zero_learned','only_first','only_last','reverse']
ink,teal,blue,gray = '#16344A','#007866','#346FAC','#8399AB'
labels = ['Обучение в № 59А','Перенос из № 59','Модель только первой','Модель только второй','Обратный порядок']
fig,axes = plt.subplots(1,2,figsize=(12,5.3))
fig.subplots_adjust(left=.237,right=.965,top=.69,bottom=.20,wspace=.25)
fig.text(.04,.895,'Когда менять прогноз — до выбора длины или после?',size=20,color=ink,weight='bold')
fig.text(.04,.81,'№ 59А   ·   396 эпизодов, где ни одна одиночная правка не помогла и сработал только один порядок.',
         size=12,color=ink)
for j,(ax,part) in enumerate(zip(axes,parts)):
    ax.set_title(['Сначала обновить прогноз','Сначала выбрать длину'][j],loc='left',
                 color=ink,size=13,weight='bold',pad=10)
    for i,tag in enumerate(tags):
        hits = part[tag+'_hit'].sum()
        frac = hits/len(part)
        color = [teal,blue,gray,gray,gray][i]
        ax.barh(i,1,color='#EFF3F6',height=.57)
        ax.barh(i,frac,color=color,height=.57)
        ax.text(1.02,i,f'{hits} / {len(part)}',ha='left',va='center',color=ink,size=11)
    ax.set_xlim(0,1.31)
    ax.set_yticks(range(len(labels)),labels if j==0 else ['']*len(labels))
    ax.invert_yaxis()
    ax.set_xticks([0,.5,1],['0','50%','100%'])
    ax.tick_params(length=0,pad=7,labelcolor=ink,labelsize=11)
    ax.spines[:].set_visible(False)
fig.text(.04,.045,'В каждой строке показано число подтверждений. В обеих группах разрешено одно реальное испытание.',
         size=11,color=ink)
fig.savefig(root/'results/order.png',dpi=150)
