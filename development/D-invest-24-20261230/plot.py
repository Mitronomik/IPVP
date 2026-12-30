from prior.model import rows
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
tests=rows('deltas')
def vals(label):return [float(r['delta']) for r in tests if r['test']==label]
ink='#15344a';green='#00776a';rust='#bb482c';gray='#627d93'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':10})
fig,(a,b)=plt.subplots(1,2,figsize=(13,5.5),gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.055,right=.965,top=.75,bottom=.22,wspace=.50)
fig.text(.055,.907,'D-invest-24    /    Когда ошибка обходится дороже',size=19,weight='bold')
fig.text(.055,.842,'Левый график показывает, кому достались дополнительные проверки. Справа — результат при разных штрафах.',size=11)
a.set_title('Разница в числе пар наблюдений',loc='left',pad=12,weight='bold')
for l,dx,co,lab in [('extra_pairs_for_high_cost',-.17,green,'В пользу договора с четырёхкратным убытком'),
                   ('extra_pairs_for_worse_if_both_bad',.17,gray,'В пользу более убыточной стратегии при равных условиях')]:
    a.bar(np.arange(12)+dx,vals(l),width=.32,color=co,label=lab)
a.set_xticks(np.arange(12),range(901,913),fontsize=8)
a.set_xlabel('Блок задач',labelpad=7)
a.legend(loc='upper left',bbox_to_anchor=(-.025,-.155),frameon=False,fontsize=9)
a.axhline(0,color=ink,lw=.8)
b.set_title('Средняя чистая выплата',loc='left',pad=12,weight='bold')
data={r['policy']:float(r['net']) for r in rows('summary') if r['cost_group']=='mixed'}
order=['best','Risk','Price','Net','Equal','Blind','Flip']
names=['Предел задним числом','30 большей оценке риска','30 дорогому договору','Выбор сети','Поровну','Цена скрыта','Цена перепутана']
data['best']=np.mean([float(r['hindsight_even_after_draw']) for r in rows('bounds') if r['world'] in ('41','14')])
for i,k in enumerate(order):
    x=data[k]
    b.barh(i,x,height=.62,color=green if k=='Net' else rust if k=='best' else gray)
    b.text(x-.00045,i,f'{x:.5f}'.replace('.',','),ha='right',va='center',fontsize=9,weight='bold' if k=='Net' else 'normal')
b.set_yticks(range(len(order)),names,fontsize=9)
b.get_yticklabels()[3].set_weight('bold')
b.invert_yaxis();b.set_xlim(-.0375,.0001);b.axvline(0,color=ink,lw=1)
b.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.2f}'.replace('.',',')))
b.set_xticks([-.03,-.02,-.01,0])
b.set_xlabel('Бесплатный отказ даёт 0',labelpad=9)
for ax in [a,b]:
    ax.spines[:].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y' if ax is a else 'x',color='#d9e3ea');ax.tick_params(length=0,pad=6)
fig.savefig('results/cost.png',dpi=155)
