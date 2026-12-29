from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]/'results'
data=pd.read_csv(root/'trajectory.csv')
curves=data[(data.group=='16')&(data.arm=='B41')].groupby(['scene','step']).mean(numeric_only=True)
ink='#142D42'
teal,orange,blue='#007B70','#BF501F','#4564AF'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
fig,(a,b)=plt.subplots(1,2,figsize=(13.5,5.5))
fig.subplots_adjust(left=.06,right=.97,bottom=.235,top=.75,wspace=.22)
fig.text(.025,.908,'Один ложный сигнал задерживает поиск нового события',weight='bold',size=19)
fig.text(.025,.835,'ИПВП   /   № 41      •      13 основных линий, 6 656 парных историй      •      Доля действий по ходам',size=11,color='#51697D')
for ax in (a,b):
    ax.set_ylim(-3,104)
    ax.set_axisbelow(True)
    ax.set_yticks(range(0,101,25),[str(i)+'%' for i in range(0,101,25)])
    ax.grid(axis='y',color='#DDE4EB')
    ax.set_xlim(.7,24.3)
    ax.set_xticks([1,4,7,10,13,16,19,22,24])
    ax.axvspan(6.5,12.5,color='#EAF0F5',zorder=-2)
for ax,title,metric,lines in [
 (a,'Как часто сеть проверяет старое место A','old',
 [('ABA','Возврат A',teal),('ABC','Новое C',blue),('false_positive','C и ложный сигнал в A',orange)]),
 (b,'Как часто сеть находит верное место C','correct',
 [('ABC','Обычный шум',blue),('false_positive','Ложный сигнал в A',orange)])]:
    ax.set_title(title,loc='left',size=13,weight='bold',pad=10)
    for name,label,col in lines:
        ax.plot(np.arange(1,25),curves.loc[name][metric]*100,lw=2.3,color=col,marker='o',ms=4,label=label)
    ax.legend(frameon=False,ncol=len(lines),loc='upper center',bbox_to_anchor=(.5,-.13),fontsize=9)
fig.text(.025,.071,'Ходы отсчитаны от второй смены условий. Затенён интервал оценки отказа от A, ходы 7–12.',size=10,color='#51697D')
fig.text(.025,.028,'Оранжевая линия показывает, что случилось, когда при первой самостоятельной проверке A сеть всегда получала единицу.',size=10,color='#51697D')
fig.savefig(root/'rejection.png',dpi=150)
