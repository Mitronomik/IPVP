"""Render frozen profile data only."""
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
def rows(file):
    return list(csv.DictReader(open('results/'+file+'.csv')))
focus=rows('focus')
curves=rows('price')
names=['full11','full23','full37']
colors=['#007765','#bb4b18','#6252a6']
ink='#17354b'
fig,axs=plt.subplots(1,2,figsize=(12,5.7))
fig.subplots_adjust(left=.065,right=.97,top=.75,bottom=.22,wspace=.25)
fig.text(.032,.907,'Когда сеть готова платить за знание',color=ink,weight='bold',size=21)
fig.text(.032,.835,'Вероятность первой пробы B, %. Стартовый риск ошибки у A — 27%, у B — 30%.',size=12,color=ink)
ax,bx=axs
ax.set_title('Одинаковые 9 ошибок в 30 измерениях',weight='bold',color=ink,pad=14)
bx.set_title('Шесть продолжений, ошибки 0 / 2 / 7',weight='bold',color=ink,pad=14)
for x in axs:
    x.set_axisbelow(True)
    x.grid(axis='y',color='#d9e3ea')
    x.set(ylim=(-4,104),yticks=[0,25,50,75,100])
    x.spines[:].set_visible(False)
    x.tick_params(length=0,pad=7,colors=ink)
for k,name in enumerate(names):
    series=[r for r in curves if r['agent']==name]
    col=colors[k]
    ax.bar(np.arange(4)+(k-1)*.23,[float(series[0]['p_'+str(i)])*100 for i in [1742,26,1882,166]],width=.21,color=col,label='Сеть '+name[4:])
    bx.plot([100*float(r['fee']) for r in series],[float(r['p_1742'])*100 for r in series],lw=2.2,color=col)
    ax.scatter(np.arange(4)+(k-1)*.23,[float(series[0]['p_'+str(i)])*100 for i in [1742,26,1882,166]],s=10,color=col)
ax.set_xticks(np.arange(4),['6 из 6\n0 / 2 / 7','0 из 6\n0 / 2 / 7','6 из 6\n3 / 3 / 3','0 из 6\n3 / 3 / 3'])
ax.set_xlabel('Прошлые продолжения и ошибки по сериям',color=ink,labelpad=8)
ref=next(float(r['optimal_advantage']) for r in focus if r['id']=='1742')
bx.axvline(100*ref,color=ink,ls='--',lw=1.6,label='Выгодный предел цены')
bx.set(xlim=(0,8),xticks=[0,1,2,3,4,5,6,7,8])
bx.set_xlabel('Надбавка за пробу, сотые доли ошибки',color=ink,labelpad=8)
fig.legend(loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.007),labelcolor=ink)
fig.savefig('results/price.png',dpi=150)
print(matplotlib.__version__)
