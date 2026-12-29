"""Rebuild visual summary from the scored tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter
import pandas as pd
from pathlib import Path

out = Path(__file__).resolve().parents[1]/'results'
prof = pd.read_csv(out/'profile.csv').query("panel=='16'").groupby('j').sum(numeric_only=True)
rates = (prof.asked/prof.n).loc[15:33]
prices = pd.read_csv(out/'prices.csv').groupby(['mode','fee']).ask.mean()
ink, blue, red, grid = '#152D40', '#087D79', '#BD4A29', '#E1E9EB'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
                     'font.family':'DejaVu Sans','font.size':11})
fig, (a,b) = plt.subplots(1,2,figsize=(12,5.1))
fig.subplots_adjust(left=.075,right=.965,bottom=.22,top=.72,wspace=.27)
fig.text(.032,.90,'Когда сеть проверяет происхождение записей',weight='bold',size=20)
fig.text(.033,.824,'№ 45 и 45А    /    13 основных линий    /    доля оплаченных проверок',size=11.5)
for ax in (a,b):
    ax.set_ylim(0,1.08)
    ax.set_yticks([0,.25,.5,.75,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=grid)
    ax.tick_params(length=0,pad=7)
    ax.spines[:].set_visible(False)
a.set_title('Обычные архивы, цена 0,002',loc='left',size=13,weight='bold',pad=10)
a.bar(rates.index,rates,color=[blue if 22<=i<=26 else ink for i in rates.index],width=.76)
a.set_xticks(range(16,33,2))
a.set_xlim(14.5,33.5)
a.set_xlabel('Ошибки в первой серии из 48 записей',labelpad=9)
b.set_title('Одинаковые сводки, 24 ошибки',loc='left',size=13,weight='bold',pad=10)
for mode,color,label in [('origin',blue,'№ 45'),('gap',red,'№ 45А без 22–26')]:
    x = prices[mode]
    b.plot(x.index,x,color=color,marker='o',ms=4.5,lw=2.4,label=label)
b.legend(loc='center',bbox_to_anchor=(.437,.53),frameon=True,facecolor='white',
         framealpha=1,edgecolor='none',fontsize=9,handlelength=1.2)
b.set_xticks([0,.002,.005,.008,.011,.014])
b.set_xlim(-.0003,.0154)
b.xaxis.set_major_formatter(FuncFormatter(lambda x,p:('%.3f'%x).replace('.',',') if x else '0'))
b.set_xlabel('Цена проверки происхождения',labelpad=9)
fig.text(.033,.029,'Справа показан дополнительный анализ после основного теста. Цена пакета новых наблюдений во всех случаях равна 0,025.',fontsize=10)
fig.savefig(out/'origin.png',dpi=165)
