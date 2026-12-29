from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]/'results'
data=pd.read_csv(root/'sizes.csv')
data=data[(data.group=='16')&(data.panel=='main')]
transfer=pd.read_csv(root/'source.csv')
transfer=transfer[(transfer.group=='16')&(transfer.model=='full')&(transfer.subset=='all')]
ink,teal,orange,blue='#142D42','#007B70','#BF501F','#4564AF'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
fig,(a,b)=plt.subplots(1,2,figsize=(13.5,5.75))
fig.subplots_adjust(left=.06,right=.97,bottom=.245,top=.75,wspace=.24)
fig.text(.025,.908,'Когда сеть запрашивает ещё 24 наблюдения',weight='bold',size=19)
fig.text(.025,.83,'ИПВП   /   № 43 и 43А      •      13 основных линий      •      В обоих опытах данные стоят часть вознаграждения',size=11,color='#51697D')
for ax in (a,b):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DDE4EB')
a.set_title('№ 43   ·   Доля запросов при цене 0,015',loc='left',size=13,weight='bold',pad=10)
b.set_title('№ 43А   ·   Доверие шумному повтору',loc='left',size=13,weight='bold',pad=10)
for name,col,label in [('full',teal,'Сеть видит объём истории'),('blind',blue,'Только доли')]:
    x=data[data.model==name].groupby('n').cheap.mean()
    a.plot(range(len(x)),100*x.values,color=col,label=label,lw=2.6,marker='o',ms=6)
a.set_ylim(-1.5,33)
a.set_xticks(range(len(x)),x.index)
a.set_yticks(range(0,31,10),[f'{i}%' for i in range(0,31,10)])
a.set_xlabel('Число проверенных ответов',labelpad=9)
a.legend(frameon=False,ncol=1,loc='upper right',fontsize=10)
y=transfer.groupby('n').wrong.mean().loc[['4','12','48','192','copies']]*100
b.set_ylim(-1.5,40)
b.set_yticks(range(0,41,10),[f'{i}%' for i in range(0,41,10)])
bars=b.bar(range(5),y.values,color=[teal]*4+[orange],width=.66)
b.bar_label(bars,labels=[f'{v:.2f}'.replace('.',',')+'%' for v in y],padding=4,fontsize=10)
b.set_xticks(range(5),['4','12','48','192','192 строки\nиз 4 случаев'])
b.set_xlabel('Объём истории, который видит сеть',labelpad=8)
fig.text(.025,.068,'Справа показано, как часто сеть выбирала бесполезный источник, когда он был предложен. Цена запроса в № 43А равна 0,008.',size=10,color='#51697D')
fig.text(.025,.026,'Последний столбец — те же четыре наблюдения, каждое из которых учтено 48 раз. Признака дублирования у сети нет.',size=10,color='#51697D')
fig.savefig(root/'experience.png',dpi=150)
