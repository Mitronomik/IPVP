from core import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig=plt.figure(figsize=(13,8),dpi=140)
fg='#172e42';muted='#465f74';blue='#246799';warm='#bc5428'
fig.text(.065,.935,'Доверие к указателю при смене его надёжности',fontsize=21,weight='bold',color=fg)
fig.text(.065,.88,'Выбор верной ячейки памяти на двух последних шагах, %   /   3 072 основы, 4 момента смены',fontsize=13,color=muted)
a=fig.add_axes([.09,.52,.86,.27])
s=rows('summary')
sel=[next(r for r in s if (r['mode'],r['arm'])==t) for t in [('Prior75','Slot'),('Prior50','Slot'),('Prior75','Rel'),('Prior50','Rel'),('Ref','switch')]]
a.set_ylim(0,104);a.set_yticks(range(0,101,25));a.grid(axis='y',color='#dfe6ef');a.set_axisbelow(True)
for k,offset,c,name in [('HL',-.18,warm,'Указатель испортился'),('LH',.18,blue,'Указатель исправился')]:
    bars=a.bar(np.arange(5)+offset,[100*float(r[k]) for r in sel],.34,color=c,label=name)
    a.bar_label(bars,labels=[f'{t.get_height():.1f}'.replace('.',',') for t in bars],padding=3,fontsize=11,color=fg)
a.set_xticks(np.arange(5),['Slot · 75/25','Slot · 50/50','Rel · 75/25','Rel · 50/50','Смена после ошибки'])
a.legend(ncol=2,frameon=False,bbox_to_anchor=(0,1.005),loc='lower left',borderaxespad=0,fontsize=11)
fig.text(.065,.39,'Почему важна первая операция',fontsize=17,color=fg,weight='bold')
fig.text(.065,.345,'Одна и та же история для всех Rel 50/50. Первый ответ ошибочен, затем десять успешных.',fontsize=12,color=muted)
b=fig.add_axes([.102,.123,.84,.18])
from matplotlib.colors import ListedColormap
cases=[r['actions'] for r in rows('examples') if r['mode']=='Prior50' and r['outcomes']=='-++++++++++']
b.imshow([[int(v=='I') for v in x] for x in cases],cmap=ListedColormap([blue,warm]),aspect='auto')
b.set_yticks(np.arange(5),['Старт '+str(i) for i in SEEDS]);b.set_xticks(np.arange(12),np.arange(1,13))
b.set_xticks(np.arange(-.5,12),minor=True);b.set_yticks(np.arange(-.5,5),minor=True)
b.grid(which='minor',color='white',linewidth=2)
for ax in [a,b]:
    ax.spines[:].set_visible(False);ax.tick_params(which='both',length=0,pad=6,colors=muted,labelsize=11)
fig.text(.1,.045,'Номер решения',color=muted,fontsize=11)
fig.text(.33,.045,'■  Следовать указателю',color=blue,fontsize=12)
fig.text(.59,.045,'■  Выбрать противоположную ячейку',color=warm,fontsize=12)
fig.savefig('results/overview.png')
