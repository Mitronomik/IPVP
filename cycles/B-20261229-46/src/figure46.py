"""Rebuild the figure from scored data."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np
out = Path(__file__).resolve().parents[1]/'results'
d = pd.read_csv(out/'depths.csv').query("panel=='16' and fee==0.0005")
a = d.groupby('depth').mean(numeric_only=True)
s = pd.read_csv(out/'distribution_shift.csv')
navy, teal, orange, grey = '#13324A','#007F79','#B84B2D','#E1E9EB'
plt.rcParams.update({'font.size':11,'text.color':navy,'xtick.color':navy,
    'ytick.color':navy,'axes.labelcolor':navy,'font.family':'DejaVu Sans'})
fig,(left,right) = plt.subplots(1,2,figsize=(12,5.25))
fig.subplots_adjust(left=.075,right=.965,top=.72,bottom=.22,wspace=.31)
fig.text(.035,.90,'Сколько сверок нужно для решения',weight='bold',size=20)
fig.text(.035,.822,'ИПВП   /   № 46     •     13 основных линий     •     16 пар за сверку     •     цена 0,0005',size=12)
for ax in (left,right):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=grey)
    ax.tick_params(length=0,pad=7)
    ax.spines[:].set_visible(False)
left.set_title('Доля задач, дошедших до сверки',weight='bold',size=13,loc='left',pad=14)
p = a.reached.iloc[1:].values
left.bar(np.arange(1,7),p,color=[navy]+[teal]*5,width=.64)
left.set_ylim(0,1.14)
left.set_xticks(range(1,7))
left.yaxis.set_major_formatter(PercentFormatter(1))
left.set_xlabel('Номер сверки',labelpad=9)
for i,y in enumerate(p):
    left.text(i+1,y+.035,'100%' if i==0 else f'{100*y:.2f}%'.replace('.',','),ha='center',size=10)
right.set_title('Выигрыш на 1 000 решений',weight='bold',size=13,loc='left',pad=14)
right.set_ylim(0,4.55)
right.set_yticks(range(5))
right.set_xticks([0,1],['Равномерное','Неравномерное'])
right.set_xlabel('Копирование оригиналов',labelpad=9)
for i,(k,name,col) in enumerate([('trained','Сеть',teal),('retuned_opt','Оптимум для этой среды',navy)]):
    x = np.arange(2)+(i-.5)*.37
    y = s[k].values*1000
    right.bar(x,y,color=[col,orange if i==0 else col],width=.33)
    for j in range(2):
        right.text(x[j],y[j]+.09,f'{y[j]:.3f}'.replace('.',','),ha='center',size=10)
        right.text(x[j],y[j]+.39,'Сеть' if i==0 else 'Оптимум',ha='center',size=10,weight='bold')
fig.text(.035,.032,'Слева показана основная среда. Справа из выигрыша сверх резерва вычтена стоимость всех проверок и новых данных.',size=10)
fig.savefig(out/'depth.png',dpi=165)
