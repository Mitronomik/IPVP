import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from prior.model import rows
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#19344d','axes.labelcolor':'#19344d','xtick.color':'#19344d','ytick.color':'#19344d'})
fig,axes=plt.subplots(1,2,figsize=(12,5.7))
fig.subplots_adjust(top=.74,bottom=.22,left=.08,right=.985,wspace=.2)
fig.text(.035,.91,'D-invest-20   |   Когда стоит давать второй шанс?',size=20,weight='bold')
fig.text(.035,.837,'Разница с первоначальным лидером по ожидаемой прибыли после оплаты перепроверки',size=13)
dat=rows('supplement')
for ax,key,title in zip(axes,['decisions','transfer'],['Новые группы · 6 стратегий','Архив D-invest-19 · 64 стратегии']):
    sel=[x for x in dat if x['source']==key and x['seed']=='all']
    y=np.array([float(x['benefit_leader']) for x in sel])
    x=np.arange(len(y))
    ax.bar(x,y,width=.72,color=np.where(y>=0,'#087f78','#c14c35'),zorder=3)
    ax.axhline(0,color='#264058',lw=1)
    ax.axhline(y.mean(),color='#19344d',lw=1.6,ls='--',zorder=4)
    ax.set_xticks(x,[r['block'] for r in sel],fontsize=9)
    ax.set_ylim(-.161,.145)
    ax.set_yticks(np.arange(-3,3)*.05,[f'{a*.05:.2f}'.replace('.',',') for a in range(-3,3)])
    ax.grid(axis='y',color='#dee6e9')
    ax.tick_params(length=0,pad=5)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.set_title(title,loc='left',size=12,weight='bold',pad=10)
    ax.set_xlabel(('Блок' if key=='decisions' else 'Старт')+'     |     Среднее  '+f'{y.mean():+.5f}'.replace('.',','),weight='bold',labelpad=10)
fig.text(.035,.05,'Каждый столбец усредняет пять инициализаций. В стартах 424, 426 и 430 нет прибыльных стратегий в поколениях 6–15.',size=10)
fig.savefig('results/contrast.png',dpi=165)
