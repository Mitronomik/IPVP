from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]/'results'
data=pd.read_csv(root/'outcomes.csv')
main=data[(data.group=='16')&(data.panel=='matched')].groupby('world').mean(numeric_only=True).loc[['I','C','D']]
s=pd.read_csv(root/'spread.csv')
s=s[s.group=='16'].groupby(['layout','m']).fresh.mean()
ink,teal,orange,blue='#142D42','#007B70','#BF501F','#4564AF'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
fig,(a,b)=plt.subplots(1,2,figsize=(14,6))
fig.subplots_adjust(left=.055,right=.97,bottom=.235,top=.75,wspace=.22)
fig.text(.025,.908,'Как группировка записей меняет решение сети',weight='bold',size=19)
fig.text(.025,.83,'ИПВП   /   № 44 и 44А      •      13 основных линий      •      Во всех архивах 144 верных ответа из 192',size=11,color='#51697D')
for ax in (a,b):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DDE4EB')
a.set_title('№ 44   ·   Риск ошибки в оценке надёжности',loc='left',size=13,weight='bold',pad=10)
b.set_title('№ 44А   ·   Доля запросов независимых данных',loc='left',size=13,weight='bold',pad=10)
for j,(key,label,col) in enumerate([('risk','Оценка сети',teal),('target','Фактическая ошибка',blue)]):
    a.bar(np.arange(3)+.19*(2*j-1),main[key],width=.36,label=label,color=col)
a.axhline(main.risk0.mean(),color=orange,lw=2,ls='--',label='До разбивки')
a.set_ylim(0,.019)
a.set_yticks([0,.005,.01,.015],['0','0,005','0,010','0,015'])
a.set_xticks(range(3),['Независимые','Общая причина','Точные копии'])
a.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3,fontsize=9)
for name,col,label,style in [('original',teal,'По происхождению','-'),('mixed',blue,'Случайно','--'),('sorted',orange,'По результату',':')]:
    y=s.loc[name]
    b.plot(range(len(y)),100*y.values,lw=2.5,color=col,label=label,ls=style,marker='o',ms=5 if name=='original' else 0)
b.set_ylim(0,105)
b.set_yticks(range(0,101,25),[f'{i}%' for i in range(0,101,25)])
b.set_xticks(range(len(y)),y.index)
b.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3,fontsize=9)
fig.text(.025,.075,'Слева риск измерен средним квадратом отклонения доли успехов от истинной надёжности источника.',size=10,color='#51697D')
fig.text(.025,.034,'Справа по горизонтали — число независимых оригиналов. Между линиями меняется только распределение записей по сериям.',size=10,color='#51697D')
fig.savefig(root/'dependence.png',dpi=150)
