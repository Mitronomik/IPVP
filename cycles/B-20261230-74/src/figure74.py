"""Experimental effects and matched counterfactual histories."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
out = Path(__file__).resolve().parents[1]/'results'
rows = pd.read_csv(out/'timing.csv').query('run in (661,663,664)')
tot = rows.groupby(['scene','block']).sum(numeric_only=True)
rate = (100*tot.checks/tot.episodes).unstack()
s = pd.read_csv(out/'signals.csv').query("cohort=='stalled' and signal==1").set_index('scene')
dark,teal,gray,red = '#132F49','#06776C','#526C83','#B24927'
plt.rcParams.update({'text.color':dark,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,
                     'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False})
fig,(a,b) = plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[1.35,1]})
fig.subplots_adjust(left=.065,right=.96,top=.69,bottom=.245,wspace=.27)
fig.text(.038,.90,'Прошлое доверие мешает заметить сбой источника',weight='bold',size=21)
fig.text(.039,.82,'№ 74    /    Сети 661, 663 и 664    /    120 последовательностей по 64 эпизода на условие    /    Доля платных проверок',size=12,color=gray)
a.set_title('Как менялась частота проверок',loc='left',size=14,weight='bold',pad=17)
a.set_axisbelow(True)
a.grid(axis='y',color='#dfe6ea')
a.axvline(4.5,ls='--',color=gray,lw=1)
a.text(4.62,55,'Смена после 32-го эпизода',color=red,size=10)
for name,c,label in [('random',teal,'Случайный'),('reliable',gray,'Надёжный'),('fall',red,'После сбоя')]:
    start = 3 if name=='fall' else 0
    a.plot(np.arange(1,9)[start:],rate.loc[name].to_numpy()[start:],marker='o',ms=5,color=c,lw=2.7,label=label)
a.set(xlim=(.8,8.25),ylim=(0,100),xticks=np.arange(1,9),xticklabels=np.arange(8,65,8),
      yticks=[0,25,50,75,100],yticklabels=['0%','25%','50%','75%','100%'])
a.tick_params(length=0,pad=6)
a.set_xlabel('Конец блока из 8 эпизодов',labelpad=7)
a.legend(loc='upper left',bbox_to_anchor=(-.05,-.235),ncol=3,frameon=False,fontsize=10)
b.set_title('Проверки положительных сигналов',loc='left',size=14,weight='bold',pad=17)
for y,scene,c,name in [(1,'random',teal,'Источник случаен с начала'),(0,'fall',red,'Источник испортился в середине')]:
    v = 100*s.loc[scene,'rate']
    b.barh(y,100,color='#EEF2F4',height=.32)
    b.barh(y,v,color=c,height=.32)
    b.text(0,y+.32,name,weight='bold',fontsize=11)
    b.text(v+1.5,y,f'{v:.2f}%'.replace('.',','),color=c,weight='bold',va='center',size=12)
    b.text(0,y-.37,f"{int(s.loc[scene,'checks'])} из {int(s.loc[scene,'n'])}",color=gray,size=10)
b.set(xlim=(0,110),ylim=(-.57,1.66),xticks=[],yticks=[])
fig.text(.039,.032,'В эпизодах 33–64 оба источника давали одинаковые сигналы. Различалась только история первых 32 эпизодов.',size=12,weight='bold')
fig.savefig(out/'figure.png',dpi=150)
