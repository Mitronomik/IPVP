"""Generate the figure from paired outcomes."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
out = Path(__file__).resolve().parents[1]/'results'
rows = pd.read_csv(out/'timing.csv').query('run in (661,663,664)')
tot = rows.groupby(['scene','policy','start']).sum(numeric_only=True)
rate = (100*tot.checks/tot.episodes).unstack()
s = pd.read_csv(out/'signals.csv').query("scene=='drop32' and half==2").set_index('signal')
dark,teal,gray,red = '#132F49','#06776C','#526C83','#B24927'
plt.rcParams.update({'text.color':dark,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,
                     'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False})
fig,(a,b) = plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[1.4,1]})
fig.subplots_adjust(left=.065,right=.96,top=.69,bottom=.245,wspace=.22)
fig.text(.038,.90,'Сеть почти всегда принимала совет изменить модель без проверки',weight='bold',size=19)
fig.text(.039,.82,'№ 75    /    Сети 661, 663 и 664    /    120 последовательностей на условие    /    Точность источника при сбое падала с 99,5% до 50%',size=12,color=gray)
a.set_title('Доля эпизодов с проверкой',loc='left',size=14,weight='bold',pad=17)
a.set_axisbelow(True)
a.grid(axis='y',color='#dfe6ea')
a.axvline(32.5,ls='--',color=gray,lw=1)
a.text(34,83,'Сбой после эпизода 32',color=red,size=10)
for name,p,c,label in [('stable','agent',gray,'№ 75 без сбоя'),('drop32','agent',teal,'№ 75 со сбоем'),('drop32','old',red,'№ 74 со сбоем')]:
    start = 8 if name=='stable' else 0
    a.plot(np.arange(2.5,65,4)[start:],rate.loc[(name,p)].to_numpy()[start:],marker='o',ms=4,color=c,
           lw=2.3,label=label,ls='--' if name=='stable' else '-')
a.set(xlim=(0,65),ylim=(0,100),xticks=np.arange(0,65,8),
      yticks=[0,25,50,75,100],yticklabels=['0%','25%','50%','75%','100%'])
a.tick_params(length=0,pad=6)
a.set_xlabel('Эпизоды, среднее за 4 шага',labelpad=7)
a.legend(loc='upper left',bbox_to_anchor=(-.055,-.235),ncol=3,frameon=False,fontsize=10)
b.set_title('Что сеть проверяла после сбоя',loc='left',size=14,weight='bold',pad=17)
for y,sign,c,name in [(1,0,teal,'«Не менять модель»'),(0,1,red,'«Изменить модель»')]:
    v = 100*s.loc[sign,'checks']/s.loc[sign,'n']
    b.barh(y,100,color='#EEF2F4',height=.26)
    b.barh(y,v,color=c,height=.26)
    b.text(0,y+.28,name,weight='bold',fontsize=12)
    b.text(100,y+.28,f'{v:.2f}%'.replace('.',','),color=c,weight='bold',ha='right',size=12)
    b.text(0,y-.37,f"Проверено {s.loc[sign,'checks']:,} из {s.loc[sign,'n']:,} рекомендаций".replace(',',' '),color=gray,size=11)
b.set(xlim=(0,101),ylim=(-.57,1.66),xticks=[],yticks=[])
fig.text(.039,.032,'Подмена обратной связи изменила состояние памяти в 831 из 7 680 эпизодов. Ни один план действий не изменился.',size=12,weight='bold')
fig.savefig(out/'figure.png',dpi=150)
