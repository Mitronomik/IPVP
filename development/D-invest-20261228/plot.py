"""Descriptive visualization of frozen test results, no new model calls."""
import csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from pathlib import Path
out=Path('results')
def read(name):return list(csv.DictReader(open(out/(name+'.csv'))))
def series(name,s):
    return [100*float(r['first_B']) for r in read('grid_'+name+'_'+s) if float(r['a'])==.27 and int(r['stable'])==1 and float(r['r'])==1]
steps=read('steps')
def curve(s,mode):
    return [float(r['vs_A']) for r in steps if r['agent']=='full' and r['seed']==s and r['mode']==mode]
navy='#183348'
colors=['#00786C','#AC521B','#5A56AC']
fig,axes=plt.subplots(1,2,figsize=(12,5.75))
fig.subplots_adjust(left=.07,right=.97,top=.74,bottom=.22,wspace=.235)
fig.text(.032,.91,'Когда окупается риск ради информации',size=20,color=navy,weight='bold')
fig.text(.032,.839,'Метод A ошибается в 27% случаев. Начальный риск B равен 30%, а его надёжность сохраняется.',size=12,color=navy)
ax=axes[0]
ax.set_title('Вероятность начать с пробы B, %',pad=12,color=navy,weight='bold')
ax.plot(range(1,11),series('optimal','ref'),color='#82909A',lw=2,ls=':',label='Эталон')
ax.set(xlim=(.8,10.2),ylim=(-4,104),xticks=range(1,11),yticks=[0,25,50,75,100],xlabel='Сколько шагов доступно в начале')
axes[1].set_title('Сколько ошибок сэкономлено против A',pad=12,color=navy,weight='bold')
axes[1].set(xlim=(.85,8.15),xticks=range(1,9),xlabel='Сколько шагов прошло из восьми')
axes[1].axhline(0,color='#687888',lw=1)
for i,s in enumerate(('11','23','37')):
    kw=dict(color=colors[i],marker=['o','s','^'][i],ms=4.8,lw=1.9)
    ax.plot(range(1,11),series('full',s),**kw)
    for mode,ls in [('free','-'),('sham','--')]:
        axes[1].plot(range(1,9),curve(s,mode),ls=ls,**kw)
for a in axes:
    a.set_axisbelow(True);a.grid(axis='y',color='#DDE4E7')
    a.tick_params(length=0,pad=7,colors=navy,labelsize=10)
    a.xaxis.label.set_color(navy);a.xaxis.labelpad=9
    for sp in a.spines.values():sp.set_visible(False)
leg=[Line2D([],[],color=c,lw=2,marker=m,label='Сеть '+s) for c,m,s in zip(colors,['o','s','^'],['11','23','37'])]
leg.extend(Line2D([],[],lw=2,color='#607888',ls=ls,label=t) for ls,t in [(':','Оптимум слева'),('-','Честный сигнал'),('--','Подмена')])
fig.legend(handles=leg,ncol=6,loc='lower center',bbox_to_anchor=(.5,.015),frameon=False,fontsize=10)
fig.savefig(out/'horizon.png',dpi=150)
print(matplotlib.__version__)
