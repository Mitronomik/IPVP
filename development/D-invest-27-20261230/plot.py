from prior.model import rows
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
ink='#172F47';muted='#465e73';green='#007567';gold='#AD521B';blue='#416aa5'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False})
fig=plt.figure(figsize=(14,6.6),dpi=155,facecolor='#fafbf9')
fig.text(.04,.915,'D-invest-27    /    Сколько мест отдать новым проверкам?',fontsize=20,weight='bold')
fig.text(.04,.852,'Четыре раунда по 8 покупок из 24 вариантов. Бюджет всех стратегий одинаков.',fontsize=12,color=muted)
left=fig.add_axes([.165,.225,.284,.5]);right=fig.add_axes([.56,.225,.4,.5])
for ax in [left,right]:
    ax.set_facecolor('#fafbf9');ax.tick_params(length=0,pad=7);ax.set_axisbelow(True)
fig.text(.04,.77,'Доля найденных выгодных вариантов¹',fontsize=13,weight='bold')
fig.text(.56,.77,'Выплата за покупку при заданной квоте²',fontsize=13,weight='bold')
data={r['method']:r for r in rows('summary') if r['T']=='4'}
names=['Random','Border','Greedy','Native','NoMask','Closed']
vals=[100*float(data[m]['found'])/float(data[m]['opportunities']) for m in names]
idx=np.arange(len(vals));left.barh(idx,vals,color=[green if m=='Native' else '#8199aa' for m in names],height=.57)
left.set_yticks(idx,['Два случайных','Два у порога','По среднему','Сеть','Без метки опыта','Без возврата'])
left.invert_yaxis();left.set_xlim(0,68);left.set_xticks([0,20,40,60]);left.grid(axis='x',color='#dfe6ea')
for i,v in enumerate(vals):left.text(v+1,i,('%.1f%%'%v).replace('.',','),weight='bold',va='center')
right.grid(axis='y',color='#dfe6ea')
for n,color,label in [('Native',green,'Выбор сети'),('Random',blue,'Случайный выбор'),('Border',gold,'У порога')]:
    u=[float(r['net']) for r in rows('sweep') if r['selector']==n and r['downstream']=='Native']
    right.plot(range(9),u,marker='o',ms=4,color=color,label=label,lw=2,ls='-' if n=='Native' else '--')
right.axhline(float(data['Native']['net']),color=ink,ls=':',lw=1.6)
right.text(.03,.01385,'Сеть без квоты',ha='left',va='bottom',fontsize=9)
right.set_ylim(.0099,.02085);right.set_yticks(np.arange(.010,.0201,.002))
right.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:('%.3f'%x).replace('.',',')))
right.set_xticks(range(9));right.set_xlabel('Новых вариантов из восьми во 2-м и 3-м раундах',labelpad=9)
right.legend(frameon=False,ncol=3,loc='upper center',fontsize=9,columnspacing=1.1)
fig.text(.04,.09,'¹ Среди пропущенных в первом раунде. Выгодность оценена по четырём отложенным выплатам. Условия зависимы.',fontsize=10,color=muted)
fig.text(.04,.046,'² Дополнительный разбор. Линии различаются выбором новых вариантов. Уже проверенные и финальную восьмёрку ранжирует сеть.',fontsize=10,color=muted)
fig.savefig('results/returns.png')
