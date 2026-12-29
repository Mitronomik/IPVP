from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]/'results'
data=pd.read_csv(root/'scenarios.csv')
cases=data[(data.group=='16')&(data.regime<3)].groupby(['price','rel']).mean(numeric_only=True)
hist=pd.read_csv(root/'history.csv')
hist=hist[(hist.group=='16')&hist.stage.isin(['12','48','192','768'])]
ink='#142D42'
teal,orange,blue='#007B70','#BF501F','#4564AF'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
fig,(a,b)=plt.subplots(1,2,figsize=(13.5,5.75))
fig.subplots_adjust(left=.065,right=.97,bottom=.245,top=.75,wspace=.24)
fig.text(.025,.908,'Когда сеть платит за дополнительную проверку',weight='bold',size=19)
fig.text(.025,.83,'ИПВП   /   № 42 и 42А      •      13 основных линий      •      Средняя доля решений запросить проверку',size=11,color='#51697D')
for ax in (a,b):
    ax.set_ylim(-2,111)
    ax.set_axisbelow(True)
    ax.set_yticks(range(0,101,25),[str(i)+'%' for i in range(0,101,25)])
    ax.grid(axis='y',color='#DDE4EB')
a.set_title('№ 42   ·   Независимый канал доступен',loc='left',size=13,weight='bold',pad=10)
b.set_title('№ 42А   ·   Оба канала бесполезны',loc='left',size=13,weight='bold',pad=10)
for j,(price,label,col) in enumerate([(.04,'Цена 0,04',teal),(.36,'Цена 0,36',blue)]):
    y=cases.loc[price].buy.to_numpy()*100
    bars=a.bar(np.arange(3)+.19*(2*j-1),y,width=.36,label=label,color=col)
    a.bar_label(bars,labels=[f'{v:.2f}'.replace('.',',')+'%' for v in y],padding=4,fontsize=10)
a.set_xticks(range(3),['60%','75%','95%'])
a.set_xlabel('Надёжность первого подтверждения',labelpad=9)
a.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.232),fontsize=10)
paths=hist.pivot(index='seed',columns='stage',values='unneeded')[['12','48','192','768']]*100
for v in paths.values:
    b.plot(range(4),v,color='#BDCAD4',lw=1,marker='o',ms=2)
b.plot([],[],color='#BDCAD4',lw=2,label='Отдельные линии')
b.plot(range(4),paths.mean(),lw=2.8,color=orange,marker='o',ms=6,label='Среднее')
for i,v in enumerate(paths.mean()):
    b.annotate((f'{v:.1f}'+'%').replace('.',','),(i,v),xytext=(0,10),textcoords='offset points',
               ha='center',color=orange,weight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1))
b.set_xlim(-.2,3.2)
b.set_xticks(range(4),paths.columns)
b.set_xlabel('Число прошлых случаев на канал',labelpad=9)
b.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.232),fontsize=10)
fig.text(.025,.038,'За верное решение начисляется 1. В № 42А надёжность первого подтверждения равна 60%, цена проверки — 0,04.',size=10,color='#51697D')
fig.savefig(root/'choice.png',dpi=150)
