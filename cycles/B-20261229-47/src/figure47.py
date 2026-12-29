"""Generate the figure from scored CSVs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np
out = Path(__file__).resolve().parents[1]/'results'
d = pd.read_csv(out/'timeline.csv').query("panel=='16' and mode=='change'")
a = d.groupby('begin').mean(numeric_only=True)
s = pd.read_csv(out/'interventions.csv').query("panel==1 and mode=='change'")
r = s.groupby('arm').free_late.mean().loc[['discard','update','full']]
navy, teal, orange, grey = '#13324A','#007F79','#B84B2D','#E1E9EB'
plt.rcParams.update({'font.size':11,'text.color':navy,'xtick.color':navy,
    'ytick.color':navy,'axes.labelcolor':navy,'font.family':'DejaVu Sans'})
fig,(left,right) = plt.subplots(1,2,figsize=(13,5.75),gridspec_kw={'width_ratios':[1.4,1]})
fig.subplots_adjust(left=.066,right=.965,top=.72,bottom=.235,wspace=.25)
fig.text(.032,.907,'Что происходит, когда проверка перестаёт помогать',weight='bold',size=19)
fig.text(.032,.825,'ИПВП   /   № 47 и 47А     •     13 основных линий     •     момент смены скрыт от сети',size=12)
for ax in (left,right):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=grey)
    ax.tick_params(length=0,pad=7)
    ax.spines[:].set_visible(False)
    ax.set_ylim(0,1.10)
    ax.set_yticks([0,.25,.5,.75,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
left.set_title('№ 47   Доля решений по мере накопления опыта',weight='bold',size=12,loc='left',pad=10)
left.axvline(0,color='#8797A1',ls='--',lw=1.3)
for k,label,color in [('old','Старый метод',navy),('working','Рабочий канал',teal),('skip','Пропуск',orange)]:
    left.plot(a.index+32,a[k],lw=2.6,c=color,label=label)
left.set_xticks(np.arange(-1024,1537,512))
left.set_xlim(-1024,1536)
left.set_xlabel('Задачи до и после смены условий',labelpad=9)
left.legend(ncol=3,loc='upper left',frameon=False,fontsize=9.5,handlelength=1.2,columnspacing=1.15)
right.set_title('№ 47А   Самостоятельный выбор канала',weight='bold',size=12,loc='left',pad=10)
right.bar(np.arange(3),r.values,width=.65,color=[navy,teal,'#839AA8'])
for i,v in enumerate(r):
    right.text(i,v+.025,f'{100*v:.2f}%'.replace('.',','),ha='center',weight='bold',size=10)
right.set_xticks(range(3),['Проба без\nзаписи','Проба с\nзаписью','Открыты все\nответы'])
fig.text(.032,.067,'Слева показаны средние по 64 задачам. Редкие обращения к ложному каналу опущены.',size=10)
fig.text(.032,.028,'Справа — новая выборка, последние 512 задач окна наблюдения. Вынужденные пробы не засчитаны как самостоятельный выбор.',size=10)
fig.savefig(out/'switch.png',dpi=165)
