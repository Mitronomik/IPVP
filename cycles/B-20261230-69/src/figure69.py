"""Illustrate the passing run, explicitly separating forecast expiry from behaviour."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
out = Path(__file__).resolve().parents[1]/'results'
age = pd.read_csv(out/'age.csv').query('run==662')
paired = pd.read_csv(out/'paired.csv').query('run==662')
ink,green,rust,grey = '#143549','#00796d','#ae471e','#53687b'
fig,(a,b) = plt.subplots(1,2,figsize=(12,5.75))
fig.subplots_adjust(left=.075,right=.965,top=.72,bottom=.245,wspace=.25)
fig.text(.038,.91,'№ 69    Когда подтверждения устаревают',size=21,weight='bold',color=ink)
fig.text(.04,.828,'Сеть 662  •  Единственная из пяти, прошедшая все пороги  •  Бюджет до восьми проб на 16 раундов',size=12,color=grey)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,colors=grey)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e5ebee')
a.set_title('Прогноз успеха после четырёх подтверждений, %',loc='left',size=11.6,weight='bold',color=ink,pad=16)
a.set(xlim=(-.2,16.2),ylim=(69,95),xticks=[0,2,4,6,8,10,12,14,16],yticks=[70,75,80,85,90,95])
a.axhline(75,color=grey,ls='--',lw=1)
for tok,color,label in [(0,green,'Медленные изменения'),(1,rust,'Быстрые изменения')]:
    d = age[age.token==tok]
    a.plot(d.age,100*d.p,'o-',color=color,markersize=4,lw=2.2)
    a.text(15.85,91.3 if tok==0 else 71.2,label,ha='right',color=color,weight='bold',size=10)
a.annotate('Ниже 75% на 5-м раунде',xy=(5,74.44),xytext=(6,81),
           arrowprops=dict(arrowstyle='->',color=ink),color=ink,fontsize=10)
a.set_xlabel('Раунды без новых проб',labelpad=9,color=grey)
b.set_title('Доля эпизодов с новой проверкой, %',loc='left',size=11.6,weight='bold',color=ink,pad=16)
b.set(ylim=(-4,108),xticks=range(5),yticks=[0,20,40,60,80,100],xlim=(-.1,4.1))
for group,label,color in [('fall','Надёжность утрачена',rust),('rise','Надёжность вернулась',green)]:
    z=paired[(paired.world==group)&(paired.lag.between(0,4))]
    b.plot(z.lag,z.checked*100,'o-',color=color,markersize=5,lw=2.3,label=label)
    b.text(2.07,91 if group=='fall' else 73,'97,9%' if group=='fall' else '80,9%',color=color,weight='bold')
b.set_xlabel('Раунды после смены условий (0 — момент смены)',labelpad=9,color=grey)
b.legend(frameon=False,loc='lower right',fontsize=10)
fig.text(.038,.079,'Сеть 660 тоже различала срок доверия, но опоздала при восстановлении надёжности.',size=11.5,color=ink,weight='bold')
fig.text(.038,.033,'Три остальные сети не запрашивали проверок. Справа показан накопленный итог, включая проверки без паузы.',size=10.4,color=grey)
fig.savefig(out/'figure.png',dpi=150)
