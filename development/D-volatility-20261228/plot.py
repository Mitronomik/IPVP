"""Descriptive curves, eight-step bins, no pooling across initialisations."""
from pathlib import Path
import numpy as np
import csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
rows=[r for r in csv.DictReader(open('results/curves.csv')) if r['policy']=='native']
colors={11:'#116d73',23:'#bc5017',37:'#5956ad'}
fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True)
fig.subplots_adjust(top=.77,bottom=.15,left=.08,right=.96,wspace=.17,hspace=.22)
fig.patch.set_facecolor('#fbfcff')
fig.text(.032,.934,'Когда мир меняется, сети проверяют чаще',fontsize=21,weight='bold',color='#17364a')
fig.text(.033,.875,'В голубых отрезках вероятность смены лидера 9% за шаг, в белых — 0%. Веса у каждой сети постоянны.',fontsize=11,color='#334e60')
for j,(arm,title) in enumerate([('SFS','Стабильность → перемены → стабильность'),('FSF','Перемены → стабильность → перемены')]):
    for i,metric in enumerate(['share','g']):
        ax=axes[i,j]
        for k in range(3):
            if k%2!=j: ax.axvspan(128*k,128*(k+1),facecolor='#e0f0fd',zorder=-1)
        if i==0:ax.set_title(title,fontsize=12,weight='bold',pad=10,color='#17364a')
        for s,col in colors.items():
            a=np.array([float(r[metric]) for r in rows if r['arm']==arm and int(r['seed'])==s])
            ax.plot(np.arange(4,384,8),a.reshape(-1,8).mean(1),lw=2,color=col,label='Сеть '+str(s))
        ax.set_xlim(0,384);ax.set_xticks(np.arange(0,385,64))
        ax.set_ylim((0,.36) if i==0 else (.215,.465))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_yticks([0,.1,.2,.3] if i==0 else [.25,.30,.35,.40,.45])
        ax.grid(axis='y',color='#c1d0da',alpha=.6)
        ax.tick_params(length=0,pad=6,colors='#405261')
        for spine in ax.spines.values():spine.set_visible(False)
        if i:
            ax.set_xlabel('Шаг потока')
            ref=np.array([float(r['exact']) for r in rows if r['arm']==arm and r['seed']=='11' and r['exact']])
            ax.plot(np.arange(1,377),ref,'--',lw=1.5,color='#192731',label='Закон симулятора')
        if j==0:ax.set_ylabel('Доля проверок' if i==0 else 'Прогноз расхождения\nспустя 8 шагов',fontsize=11)
fig.legend(*axes[1,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.008),ncol=4,frameon=False)
fig.savefig(Path('results')/'regimes.png',dpi=145)
print(matplotlib.__version__)
