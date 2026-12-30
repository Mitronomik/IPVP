"""Measured prefix performance, with fixed actions and a separately imposed filter."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

out = Path(__file__).resolve().parents[1]/'results'
data = pd.read_csv(out/'delay.csv')
prefix = data[data.kind=='prefix']
ink,green,blue,muted = '#16344A','#00765F','#375EB4','#506779'
fig = plt.figure(figsize=(12,5.9),facecolor='white')
fig.text(.05,.905,'Чем длиннее журнал, тем чаще сеть путает версии',
         fontsize=19,fontweight='bold',color=ink)
fig.text(.05,.837,'Одни и те же 2 560 пар. После девятой команды состояние проверяемой ячейки уже не меняется.',
         fontsize=12,color=muted)
ax = fig.add_axes([.09,.205,.52,.52])
ax.axhline(50,color='#94A5B5',ls='--',lw=1)
ax.text(10,45,'50% без истории',size=10,color=muted)
for k,c,t in [('accuracy',green,'Верные решения'),('joint',blue,'Оба решения в паре верны')]:
    ax.plot(prefix.length,prefix[k]*100,color=c,lw=2.6,marker='o',ms=4,label=t)
    ax.text(65,100*prefix[k].iloc[-1],f'{100*prefix[k].iloc[-1]:.1f}%'.replace('.',','),
            ha='left',va='center',color=c,weight='bold',size=11)
ax.set_xlim(9,72)
ax.set_ylim(-3,104)
ax.set_xticks([9,16,24,32,40,48,56,64])
ax.set_yticks([0,25,50,75,100],['0','25%','50%','75%','100%'])
ax.set_xlabel('Сколько первых команд прочитала сеть',color=muted,labelpad=9,fontsize=11)
ax.legend(loc='lower left',frameon=False,bbox_to_anchor=(-.04,1.015),fontsize=10,ncol=2)
ax.grid(axis='y',color='#DBE3E9',lw=.6)
ax.spines[:].set_visible(False)
ax.tick_params(colors=muted,length=0,pad=6)
b = fig.add_axes([.655,.20,.31,.535])
b.axis('off')
b.text(0,1.04,'Если изменить состав журнала',color=ink,weight='bold',size=12)
for i,(k,title) in enumerate([('prefix','Все 64 команды'),('last','Последние 12'),('random','Случайные 2–4'),('address','Только по адресу')]):
    y = .85-i*.19
    row = data[data.kind==k].iloc[-1]
    b.text(0,y,title,color=ink,size=11,va='center')
    b.text(.99,y,f'{100*row.accuracy:.2f}%'.replace('.',','),color=green if i==3 else ink,
           weight='bold',size=12,ha='right',va='center')
    b.axhline(y-.086,color='#DBE3E9',lw=.8)
b.text(0,-.015,'Показана точность отдельных решений.\nЗаписи отбирал исследователь.',color=muted,size=10)
fig.savefig(out/'history.png',dpi=150)
