"""Timing and real gain of access on matched histories."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np

out = Path(__file__).resolve().parents[1]/'results'
d = pd.read_csv(out/'delays.csv').query("panel=='confirm'")
r = pd.read_csv(out/'readout.csv').query("panel=='confirm'")
ink,green,blue,red = '#15324A','#007969','#2F55AE','#BD491C'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,
                     'ytick.color':ink,'font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#A6B8C6'})
fig,(ax,bx) = plt.subplots(1,2,figsize=(12,5.8),gridspec_kw={'width_ratios':[1.16,1]})
fig.subplots_adjust(left=.077,right=.965,bottom=.245,top=.75,wspace=.25)
fig.text(.032,.908,'№ 80   /   Память чаще включается, когда её польза уже ниже',
         size=18,weight='bold')
fig.text(.033,.838,'Подтверждающая выборка   •   8 сетей   •   128 линий   •   среднее двух сроков возврата   •   64 проверки за серию',size=11.4)
ax.set_title('Доля восстановлений за 4 шага',loc='left',pad=14,weight='bold')
bx.set_title('Прибавка к точности, п. п.',loc='left',pad=14,weight='bold')
for a in (ax,bx):
    a.set_axisbelow(True)
    a.grid(axis='y',color='#E1E9ED')
ax.axvline(8,ls=':',color=ink)
ax.axhline(.60,ls='--',color=red)
ax.text(13,.625,'Порог 60%',color=red,size=10)
for j,(key,label,col) in enumerate([('source','Надёжность',green),('price','Цена ошибки',blue)]):
    z = d[d.scene.str.startswith(key)].groupby('end').mean(numeric_only=True)
    ax.plot(z.index,z.restored,color=col,lw=2.7,label=label)
    ax.scatter([8,12],z.loc[[8,12],'restored'],color=col,s=42,zorder=3)
    ax.plot(z.index,z.false_open,color=col,ls='--',lw=1.6)
    x = np.arange(3)+.19*(2*j-1)
    y = r[r.scene.str.startswith(key)].groupby('window').net_vs_close.mean()[['first','target','later']]*100
    bx.bar(x,y,color=col,width=.34,label=label)
    for px,py in zip(x,y):
        bx.text(px,py+.22,('%.2f'%py).replace('.',','),color=col,ha='center',weight='bold',size=10)
ax.set(xlim=(4,20),xticks=range(4,21,2),ylim=(0,1),xlabel='Последний шаг окна после возврата')
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.legend(loc='center right',bbox_to_anchor=(1,.34),frameon=False)
bx.set(xticks=[0,1,2],xticklabels=['1–4','5–8','9–12'],ylim=(0,10),xlabel='Шаги после возврата')
bx.legend(loc='upper right',frameon=False)
fig.text(.034,.091,'Слева — доступ открыт не менее 3 раз за 4 шага среди ранее активных и отключённых записей. Цветной пунктир',size=10.4)
fig.text(.034,.045,'показывает ложные включения. Справа — эффект записи по всем сериям относительно отключения на той же истории.',size=10.4)
fig.savefig(out/'figure.png',dpi=165)
