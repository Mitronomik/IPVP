from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]/'results'
data=pd.read_csv(root/'trajectory.csv')
data=data[(data.group=='16')&(data.anchor=='r')&(data.step>=-2)&(data.step<12)]
probes=pd.read_csv(root/'probes.csv')
probes=probes[probes.group=='16'].groupby(['point','scene']).mean(numeric_only=True)
ink='#142D42'
colors=['#007B70','#BF501F','#4564AF']
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
fig,(a,b)=plt.subplots(1,2,figsize=(13,5.1),gridspec_kw={'width_ratios':[1.45,1]})
fig.subplots_adjust(left=.055,right=.978,bottom=.2,top=.75,wspace=.31)
fig.text(.025,.908,'Когда сеть снова проверяет старое место A',weight='bold',size=20)
fig.text(.025,.835,'ИПВП   /   № 40 и 40А      •      13 основных линий, по 512 историй в каждой серии',size=11,color='#51697D')
for ax in (a,b):
    ax.set_ylim(-3,104)
    ax.set_axisbelow(True)
    ax.set_yticks(range(0,101,25),[str(i)+'%' for i in range(0,101,25)])
    ax.grid(axis='y',color='#DDE4EB')
a.set_title('№ 40   ·   Доля проверок A по ходам',loc='left',size=13,weight='bold',pad=10)
a.axvspan(-1.3,.5,color='#EAF0F5')
a.set_xlim(-1.3,12.4)
for col,key,name in zip(colors,['ABA','ABC','ABB'],['Возврат A','Новое C','Осталось B']):
    v=data[data.scene==key].groupby('step').old.mean()
    a.plot(v.index+1,v*100,lw=2.4,color=col,marker='o',ms=4.5,label=name)
a.set_xticks(range(-1,13),['','до']+list(range(1,13)))
a.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.13),fontsize=10)
b.set_title('№ 40А   ·   Роль архива в выборе A',loc='left',size=13,weight='bold',pad=10)
sub=probes.loc[[('r3','ABA'),('r3','ABC'),('r3','ABB'),('r9','ABA')]]
for i,(key,label,col) in enumerate([('actual','С архивом',ink),('off','Отключён на один ход','#94A9B9')]):
    bars=b.bar(np.arange(4)+.19*(2*i-1),sub[key]*100,width=.36,label=label,color=col)
    b.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
b.set_xticks(range(4),['A · 4','C · 4','B · 4','A · 10'])
b.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.13),fontsize=9)
fig.text(.025,.03,'Ходы отсчитаны от второй развилки. В правой части буква обозначает условие после развилки, число — номер хода.',size=10,color='#51697D')
fig.savefig(root/'memory.png',dpi=150)
