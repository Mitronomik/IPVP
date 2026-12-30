"""Descriptive event curves from purchased schedules on the second panel."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from audit import read,here

root=here/'rare'
data=read(root,'worlds')
t=np.arange(-16,32)
col=['#006F6A','#AC4916','#536484']
fig,axes=plt.subplots(1,2,figsize=(11.7,5.25))
fig.subplots_adjust(left=.069,right=.978,bottom=.23,top=.75,wspace=.165)
plt.rcParams.update({'svg.fonttype':'path','svg.hashsalt':'check-02'})
fig.text(.065,.918,'Когда сеть обращается к резервной паре',size=19,weight='bold',color='#182B44')
fig.text(.066,.848,'Доля решений с выбором B  ·  384 истории на сеть  ·  линия — среднее трёх сетей, полоса — их разброс',size=10.4,color='#41536c')
for idx,ax in enumerate(axes):
    anchor=data['u' if idx==0 else 'v']
    ax.axvspan(0,32,color='#f2f5fa')
    ax.axvline(0,color='#87929e',lw=1,ls=':')
    for j,(name,ref,label) in enumerate([('swap','','Редкие смены в обучении'),('swap','ref_','Частые смены в обучении'),('stable','','Стабильный мир, редкие смены в обучении')]):
        q=np.stack([read(root,ref+name+n)['net'][np.arange(384)[:,None],anchor[:,None]+t].mean(0) for n in '123'])
        ax.fill_between(t,q.min(0),q.max(0),color=col[j],alpha=.14,lw=0)
        ax.plot(t,q.mean(0),color=col[j],lw=2.2,ls=['-','--',':'][j],label=label)
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#cad2db')
    ax.tick_params(length=0,pad=6,colors='#40546a')
    ax.set_xticks(np.arange(-16,32,8))
    ax.set_xlim(-16,31)
    ax.set_ylim(-.018,1.02)
    ax.set_yticks(np.arange(0,1.01,.25))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y',color='#d5dde5',lw=.65)
    ax.set_title(['Резерв становится полезным','Исходная пара снова полезна'][idx],loc='left',size=12,weight='bold',pad=10,color='#182B44')
    ax.set_xlabel('Шаг относительно перемены',labelpad=9,color='#40546a')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.018),fontsize=10)
fig.savefig(here/'results'/'timing.svg',metadata={'Date':None})
