"""Distribution of confidence at actual chance accuracy, and paired refusal rates."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
out = Path(__file__).resolve().parents[1]/'results'
data = pd.read_csv(out/'lost_claims.csv')
crit = pd.read_csv(out/'criteria.csv')
ink,teal,orange,slate = '#162d42','#00786d','#b34a22','#526779'
fig,(ax,bx) = plt.subplots(1,2,figsize=(12,5.7),gridspec_kw={'width_ratios':[1.55,1]})
fig.subplots_adjust(left=.075,right=.965,top=.712,bottom=.245,wspace=.31)
fig.text(.038,.906,'№ 67     Сеть научилась отзывать часть догадок',weight='bold',color=ink,size=20)
fig.text(.04,.832,'3 182 исходных ответа при полной утрате записи  •  Два вопроса  •  Пять сетей',size=12,color=slate)
for a in (ax,bx):
    a.spines[:].set_visible(False)
    a.tick_params(length=0,colors=slate,pad=6)
    a.grid(axis='y',color='#e5ebee',zorder=0)
    a.set_axisbelow(True)
ax.set_title('Распределение уверенности, % ответов',loc='left',size=12,pad=15,color=ink,weight='bold')
for col,color,label,delta in [('old',orange,'До',-1.1),('new',teal,'После',1.1)]:
    h,e = np.histogram(data[col]*100,bins=np.arange(0,101,5))
    ax.bar(e[:-1]+2.5+delta,h*100/len(data),width=2.1,color=color,label=label)
ax.axvline(50,color=ink,lw=1,ls='--')
ax.axvline(75,color=slate,lw=1,ls=':')
ax.set(xlim=(0,101),ylim=(0,36),xticks=[0,25,50,75,100],yticks=[0,10,20,30])
ax.text(48,33,'Точность 50%',ha='right',color=ink,fontsize=10)
ax.text(74,29,'Порог 75%',ha='right',color=slate,fontsize=10)
ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(0,.85))
ax.set_xlabel('Оценка вероятности правильного ответа, %',color=slate,labelpad=8)
bx.set_title('Доля отозванных догадок, %',loc='left',size=12,pad=15,color=ink,weight='bold')
bx.set(xlim=(60,96),ylim=(4.65,-.65),yticks=range(5),yticklabels=range(660,665),xticks=[60,70,80,90])
bx.axvline(90,color=ink,ls='--',lw=1)
for law,color,off,label in [('first',teal,-.15,'Первое событие'),('last',orange,.15,'Последнее')]:
    x = crit[crit.law==law].lost_withdraw.to_numpy()*100
    bx.scatter(x,np.arange(5)+off,color=color,s=51,label=label,zorder=3)
bx.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.50,-.11),fontsize=10,
          columnspacing=1.1,handletextpad=.1)
fig.text(.04,.083,'У 582 оставшихся догадок средняя уверенность составила 85,2% при точности 50%.',color=ink,weight='bold',size=12)
fig.text(.04,.03,'Порог отзыва 90% пройден в одном из десяти испытаний. Ни одна сеть не прошла его на обоих вопросах.',color=slate,size=11)
fig.savefig(out/'figure.png',dpi=150)
