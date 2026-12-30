from prior.model import rows
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
ink='#16324a';green='#00776a';rust='#b7472d';gray='#627d93'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':10})
fig,(a,b)=plt.subplots(1,2,figsize=(13.5,5.6),gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.18,right=.967,top=.75,bottom=.22,wspace=.31)
fig.text(.035,.91,'D-invest-26    /    Чему сеть научилась на собственных решениях',size=18,weight='bold')
fig.text(.035,.847,'576 новых задач × 5 инициализаций   •   2 перестановки цены ошибки   •   8 повторов для оценки последствий',size=11)
a.set_title('Средняя чистая выплата',loc='left',pad=12,weight='bold')
data={r['method']:float(r['net']) for r in rows('summary') if r['group']=='mixed'}
data['Mix']=float(next(r['mix'] for r in rows('summary') if r['method']=='Own' and r['group']=='mixed'))
order=['GateB25','Full','Probe','Own','ForceB','Init','Mix']
for i,k in enumerate(order):
    x=data[k]
    a.barh(i,x,height=.62,color=green if k=='Own' else gray)
    a.text(x+.00008,i,f'{x:.5f}'.replace('.',','),ha='left',va='center',weight='bold' if k=='Own' else 'normal')
a.set_yticks(range(7),['Модель D25','Все ответы','Доп. разведка','Свой опыт','Покупать всегда','До обучения','Случайный отбор¹'])
a.invert_yaxis();a.set_xlim(0,.0064);a.set_xticks([0,.002,.004,.006]);a.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.3f}'.replace('.',',')))
a.set_xlabel('Отказ от всех покупок даёт 0',labelpad=9)
b.set_title('Как сеть оценила свои решения',loc='left',pad=12,weight='bold')
d=[r for r in rows('own_subsets') if r['method']=='Own' and r['block']=='pooled']
for shift,col,key,label in [(-.175,gray,'forecast','Прогноз сети'),(.175,green,'actual','Выплата за покупку')]:
    vals=[float(r[key]) for r in d]
    b.bar(np.arange(2)+shift,vals,width=.33,color=col,label=label)
    for i,x in enumerate(vals):
        b.text(i+shift,x+np.sign(x)*.0009,f'{x:+.5f}'.replace('.',','),ha='center',va='bottom' if x>0 else 'top',weight='bold',size=9)
b.axhline(0,color=ink,lw=.8);b.set_ylim(-.026,.025)
b.set_xticks([0,1],['Отказались\n3 207 случаев','Купили\n2 553 случая'])
b.set_yticks([-.02,-.01,0,.01,.02])
b.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.2f}'.replace('.',',')))
b.legend(frameon=False,loc='upper left',fontsize=9)
for ax in [a,b]:
    ax.spines[:].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y' if ax is b else 'x',color='#d9e3ea');ax.tick_params(length=0,pad=6)
fig.text(.035,.054,'¹ Число покупок сохранено в каждой группе. Справа для отказов показано, что принесла бы покупка. Эти выплаты сеть не получала.',fontsize=10)
fig.savefig('results/decisions.png',dpi=155)
