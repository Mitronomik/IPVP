"""Replot selected diagnostics from the published tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parents[1]/'results'
a = pd.read_csv(out/'outcomes.csv').query("panel=='16'").sort_values('seed')
b = pd.read_csv(out/'cold.csv').query("kind=='update' and prior==0.5").sort_values('seed')
c = pd.read_csv(out/'coverage.csv').query("kind=='update' and prior==0.5")
navy,teal,orange,grey = '#13324A','#007F79','#B84B2D','#E1E9EB'
plt.rcParams.update({'font.size':11,'text.color':navy,'xtick.color':navy,
    'ytick.color':navy,'axes.labelcolor':navy,'font.family':'DejaVu Sans'})
fig,(left,right) = plt.subplots(1,2,figsize=(13.4,6.1),gridspec_kw={'width_ratios':[1.18,1]})
fig.subplots_adjust(left=.06,right=.959,top=.72,bottom=.228,wspace=.28)
fig.text(.032,.907,'Когда сеть возвращается к проверке',weight='bold',size=20)
fig.text(.032,.831,'ИПВП   /   № 48, 48А и 48Б     •     13 основных линий     •     64 решения в серии',size=12)
for ax in (left,right):
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=grey)
    ax.tick_params(length=0,pad=7)
    ax.spines[:].set_visible(False)
left.set_title('Когда оплачена первая проба',weight='bold',size=13,loc='left',pad=14)
left.set_xlim(0,73)
left.axvspan(2,16,color='#E0F2EF')
left.axvline(64,lw=1,color=grey)
y = np.arange(1,14)
left.set_ylim(13.7,.3)
left.set_yticks(y)
left.set_ylabel('Линия')
x0 = a['first'].to_numpy()
x1 = np.where(b['first']<0,70,b['first'])
left.hlines(y,x0,x1,color='#B6C5CC',lw=1)
left.scatter(x0,y,color=teal,s=40,zorder=3)
left.scatter(x1,y,color=orange,s=40,zorder=3,marker='D')
left.set_xticks([1,8,16,24,32,40,48,56,64,70],['1','8','16','24','32','40','48','56','64','нет'])
left.set_xlabel('Шаг проверки',labelpad=9)
right.set_title('Выигрыш за 64 шага',loc='left',weight='bold',size=13,pad=14)
right.set_xlim(0,.034)
labels = ['№ 48      Известна доставка','№ 48А    Без начальных данных',
          '№ 48Б    Контроль','№ 48Б    Расширенное обучение']
vals = [a.paid.mean(),b.net.mean()]+[c[c.arm==k].net.mean() for k in ('control','coverage')]
right.set_ylim(-.5,4.0)
right.set_yticks([])
for i,(label,v,col) in enumerate(zip(labels,vals,[teal,orange,navy,'#397B9A'])):
    pos = 3-i
    right.text(0,pos+.32,label,fontsize=11)
    right.barh(pos,v,color=col,height=.32)
    right.text(v+.0006,pos,f'{v:.5f}'.replace('.',','),ha='left',va='center',weight='bold',size=10)
right.set_xticks([0,.01,.02,.03],['0','0,01','0,02','0,03'])
right.set_xlabel('Относительно постоянного пропуска',labelpad=9)
fig.text(.033,.080,'Слева круг — № 48, ромб — № 48А. Зелёная зона обозначает заранее заданный срок возврата со 2-го по 16-й шаг.',size=10)
fig.text(.033,.037,'Справа показаны ожидаемые выплаты с учётом затрат. Два варианта № 48Б обучены заново с одинаковыми начальными весами.',size=10)
fig.savefig(out/'resume.png',dpi=165)
