"""Generate the figure from aggregate tables, without running any models."""
from core import rows
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

native=rows('summary')
paired=rows('contrast')
def value(data,metric,**keys):
    found=[float(r[metric]) for r in data if r['seed']=='all' and all(r[k]==v for k,v in keys.items())]
    assert len(found)==1
    return found[0]*100
ink='#172F47'
muted='#465C70'
red='#BD4524'
blue='#126F85'
plt.rcParams.update({'text.color':ink,'font.family':'DejaVu Sans','font.size':11})
fig=plt.figure(figsize=(12.8,7.45),facecolor='white')
fig.text(.055,.923,'D-invest-44    /    Как долго сохраняется исправление?',fontsize=21,weight='bold')
fig.text(.055,.86,'Каждый столбец показывает долю выполнений условия в своей проверке. Сравнение зафиксировано до расчётов.',fontsize=11,color=muted)
left=fig.add_axes([.211,.245,.313,.44])
right=fig.add_axes([.686,.245,.252,.44])
for ax,xx,title,desc in [(left,.055,'1    Свободная игра','Верная операция на всех шагах 10–12'),(right,.565,'2    Заданные свидетельства','Выход Rel в пользу верной операции')]:
    fig.text(xx,.762,title,fontsize=15,weight='bold')
    fig.text(xx,.715,desc,color=muted,fontsize=11.5)
    ax.set_xlim(0,116)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8,colors=ink)
    ax.set_xticks([0,25,50,75,100],['0','25','50','75','100%'],color=muted,fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#DDE6EB',lw=0.8)
def render(ax,labels,values):
    ax.set_ylim(len(labels)-.5,-.5)
    ax.set_yticks(range(len(labels)),labels)
    for i,colour in enumerate([red,blue]):
        y=np.arange(len(labels))+(i-.5)*.352
        v=values[i]
        ax.barh(y,v,height=.303,color=colour)
        for yi,vi in zip(y,v):
            if vi==0:ax.plot([0,0],[yi-.143,yi+.143],color=colour,lw=3)
            lab=(f'{vi:.1f}' if vi not in [0,100] else f'{vi:.0f}').replace('.',',')
            ax.text(vi+1.6,yi,lab,va='center',fontsize=10.4,color=colour,weight='bold')
render(left,['Slot','Rel','Смена после ошибки','Байесовский фильтр'],
       [[value(native,'retained',arm=a,policy=pol,world=w) for a,pol in
         [('Slot','native'),('Rel','native'),('Rel','switch'),('Rel','bayes')]] for w in 'AB'])
render(right,['Шаг 9\nдо пары','Шаг 11\nпосле пары'],
       [[value(paired,'right',arm='Rel',decision=t,m='3',target=w) for t in ['9','11']] for w in 'AB'])
fig.legend(handles=[Patch(color=red,label='Верна альтернатива'),Patch(color=blue,label='Верно исходное предпочтение')],loc='center',bbox_to_anchor=(.50,.126),ncol=2,frameon=False,fontsize=12)
fig.text(.055,.044,'5 сетей на интерфейс. Слева 3 072 основы на сеть и условие, ориентиры с первым выбором Rel. Справа три информативные пары.\nДва дополнительных успеха не меняют суммарные шансы в стабильном мире. На шаге 9 показан выбор до принудительного действия.',fontsize=9.6,color=muted)
fig.savefig('results/overview.png',dpi=166)
