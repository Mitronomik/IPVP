"""Descriptive averages only. No decisions use this module."""
from decide import rows,write
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from collections import defaultdict
cycles=rows('cycles');r=rows('residues')
idx=defaultdict(list)
for row in cycles:
    idx[row['group'],row['method'],int(row['cycle'])].append(row)
out=[]
for (g,m,t),values in idx.items():
    out.append(dict(group=g,method=m,cycle=t,**{k:np.mean([float(r[k]) for r in values]) if k!='move' or t>1 else '' for k in ('hit','move','risk','actual')}))
write('timeline',out)
def curve(g,m,k):
    return [v[k] for v in out if v['group']==g and v['method']==m and v['cycle']>=5]
red='#bc461a';teal='#007c76';ink='#152e49';blue='#536fb3'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':10})
fig,axs=plt.subplots(1,3,figsize=(14.5,4.9))
fig.subplots_adjust(left=.055,right=.98,top=.75,bottom=.24,wspace=.31)
fig.text(.03,.91,'Сеть находит сместившееся событие с задержкой',fontsize=19,weight='bold')
for ax in axs:
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#dfe6ed')
    ax.tick_params(length=0,pad=6)
    ax.set_ylim(0,1.01);ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xticks(np.arange(5,13))
    ax.set_xlabel('Цикл',labelpad=7)
def title(ax,s):ax.set_title(s,loc='left',pad=11,weight='bold',fontsize=12,color=ink)
ax=axs[0]
title(ax,'D08 · Полный пропуск события')
x=np.arange(8)
y=[np.mean([float(a['miss']) for a in r if int(a['phase'])==k]) for k in x]
ax.bar(x,y,color=[red]*2+[blue]*6)
for i,v in enumerate(y):ax.text(i,v+.018,f'{v*100:.0f}%',ha='center',fontsize=9)
ax.set_xticks(x);ax.set_xlabel('Позиция начала в ритме из 8 блоков')
for ax in axs[1:]:
    ax.axvline(5.5,color='#8494a2',ls='--',lw=1)
    ax.set_xlim(4.85,12.15)
ax=axs[1]
title(ax,'D09 · Попадание после сдвига')
for m,c,label in [('own',teal,'Сеть'),('react',red,'Простое правило'),('sham',blue,'Подмена сигналов')]:
    ax.plot(range(5,13),curve('shift',m,'hit'),color=c,marker='o',ms=4,lw=2.5,label=label)
ax=axs[2]
title(ax,'D09 · Смена позиции сетью')
for g,c,label in [('shift',teal,'Сдвиг'),('stable',blue,'Без сдвига'),('off',red,'Исчезновение')]:
    ax.plot(range(5,13),curve(g,'own','move'),color=c,marker='o',ms=4,lw=2.5,label=label)
for ax in axs[1:]:
    ax.legend(loc='upper left',bbox_to_anchor=(-.11,-.22),ncol=2,frameon=False,fontsize=9,columnspacing=1.2)
fig.text(.035,.075,'Среднее по трём сетям и всем сдвигам.\nПунктир — изменение перед 6-м циклом.',fontsize=9)
fig.savefig('results/phase.png',dpi=150)
