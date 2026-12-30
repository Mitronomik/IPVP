from prior.model import rows,read
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
ink='#16324a';green='#00776a';rust='#b7472d';gray='#627d93'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':10})
fig,(a,b)=plt.subplots(1,2,figsize=(13.5,5.6),gridspec_kw={'width_ratios':[1.18,1]})
fig.subplots_adjust(left=.18,right=.967,top=.75,bottom=.22,wspace=.31)
fig.text(.035,.91,'D-invest-25    /    Когда платить за проверку, а когда принять гипотезу',size=18,weight='bold')
fig.text(.035,.847,'576 задач × 5 инициализаций   •   2 перестановки цены ошибки   •   8 повторов на свежих данных',size=11)
a.set_title('Средняя чистая выплата',loc='left',pad=12,weight='bold')
data={r['method']:float(r['net']) for r in rows('summary') if r['group']=='mixed'}
data['MixB']=float(next(r['mix'] for r in rows('selection') if r['kind']=='B' and r['group']=='mixed'))
order=['GateB','ForceB','MixB','GateA','ForceA']
for i,k in enumerate(order):
    x=data[k]
    a.barh(i,x,height=.55,color=green if i==0 else rust if x<0 else gray)
    a.text(x+(.0006 if x>0 else -.0006),i,f'{x:+.5f}'.replace('.',','),ha='left' if x>0 else 'right',va='center',weight='bold')
a.set_yticks(range(5),['Оба механизма','Новый критерий','Случайные покупки¹','Только право отказа','Исходная схема'])
a.invert_yaxis();a.set_xlim(-.037,.019);a.axvline(0,color=ink,lw=.9)
a.set_xticks([-.03,-.02,-.01,0,.01]);a.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.2f}'.replace('.',',')))
a.set_xlabel('Отказ от всех покупок даёт 0',labelpad=9)
b.set_title('Принятие при одних и тех же данных',loc='left',pad=12,weight='bold')
g=read('grid');x=g['a']
for i,lab,c in [(0,'Обычный убыток',green),(1,'Четырёхкратный убыток',rust)]:
    y=(g['B'][:,1,i]>0).mean(0)*100
    b.step(x,y,where='post',label=lab,color=c,lw=2.7)
b.set_xlim(0,.40);b.set_ylim(-4,106);b.set_yticks([0,20,40,60,80,100],['0','20%','40%','60%','80%','100%'])
b.set_xticks([0,.1,.2,.3,.4]);b.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.1f}'.replace('.',',')))
b.set_xlabel('Прогноз A по 20 парам наблюдений',labelpad=9)
b.legend(frameon=False,loc='upper left',fontsize=9)
for ax in [a,b]:
    ax.spines[:].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y' if ax is b else 'x',color='#d9e3ea');ax.tick_params(length=0,pad=6)
fig.text(.035,.063,'¹ Та же доля покупок и новый критерий. Справа показана доля из пяти сетей, принимающих гипотезу на заданной сетке прогнозов.',fontsize=10)
fig.savefig('results/decisions.png',dpi=155)
