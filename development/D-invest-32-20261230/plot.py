"""Render only recorded tables. Left is planned, right is exploratory."""
from world import rows,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#172F47';green='#007961';amber='#BE4B1E';slate='#597693'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11})
fig,(a,b)=plt.subplots(1,2,figsize=(13.4,6),gridspec_kw={'width_ratios':[1,1.05]})
fig.subplots_adjust(left=.085,bottom=.245,right=.955,top=.72,wspace=.31)
fig.text(.045,.908,'D-invest-32    /    Когда сведения придут сами, а когда нужен запасной канал?',size=17,weight='bold')
fig.text(.045,.83,'Слева — основной опыт и перенос. Справа — дополнительная проверка с неизменными моментами открытия источников.',size=11.5)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d9e3eb')
    ax.set(ylim=(0,109),yticks=np.arange(0,101,20))
a.set_title('Оба решения в паре верны, %',loc='left',size=13,pad=14,weight='bold')
q=rows('lengths')[:5];x=np.arange(5)
values=[100*float(r['pair']) for r in q]
a.bar(x,values,width=.62,color=[green]*3+[slate,amber])
for i,v in enumerate(values):a.text(i,v+2,('%.1f'%v).replace('.',','),ha='center',weight='bold')
a.set(xticks=x,xticklabels=[r['length'] for r in q],xlabel='Число позиций в цикле')
a.text(1,9,'Длины из обучения',color='white',ha='center',size=10,weight='bold',bbox=dict(facecolor=green,edgecolor='none',pad=4))
b.set_title('Лишняя покупка при доступном источнике, %',loc='left',size=13,pad=14,weight='bold')
for i,(k,label,color) in enumerate([('weak_temporary','Оценка +0,05',amber),('strong_temporary','Оценка +1,00',green)]):
    arr=[float(r[k])*100 for r in rows('probe_lengths')[:5]]
    b.plot(x,arr,lw=2.7,color=color,marker='o',label=label)
    for j,val in enumerate(arr):b.text(j,val+4,('%.1f'%val).replace('.',','),ha='center',color=color,weight='bold')
b.set(xticks=x,xticklabels=[r['length'] for r in q],xlabel='Число позиций в цикле',xlim=(-.28,4.28))
b.legend(loc='center left',frameon=False,bbox_to_anchor=(0,.35))
fig.text(.045,.104,'Для правильной пары нужно оплатить запасной канал при вечной недоступности и отказаться от него при временном ожидании.',size=10)
fig.text(.045,.055,'Обе положительные оценки открывают источник в одной и той же позиции. Вмешательство меняет только число, которое получает сеть.',size=10)
fig.savefig('results/overview.png',dpi=150)
