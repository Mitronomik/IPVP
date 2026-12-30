"""Descriptive figure from frozen results."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np,csv
rows=list(csv.DictReader(open('results/summary.csv')))
def col(s,p,w,k):
    return float(next(r[k] for r in rows if (r['seed'],r['policy'],r['world'])==(s,p,w)))*100
fig,axes=plt.subplots(1,2,figsize=(11.9,5.75))
fig.subplots_adjust(left=.085,right=.96,top=.74,bottom=.22,wspace=.265)
navy='#16314b';colors=['#157968','#C0502D','#5451A5']
fig.text(.04,.91,'Предпочтение C ослабло у всех трёх систем',size=19,weight='bold',color=navy)
fig.text(.04,.84,'В каждом из 2 048 эпизодов меняли местами все ответы B и C. Первое решение оставалось за исходной сетью.',size=11,color=navy)
for j,ax in enumerate(axes):
    ax.set_xlim(-.15,2.2)
    ax.set_ylim(-2,46)
    ax.set_xticks(range(3),['Исходная\nGRU','Новая оценка\n1 шаг','Новая оценка\n8 шагов'])
    ax.set_yticks(range(0,41,10))
    ax.set_title(['Разрыв в выборе полезного метода, п.п.','Полезный B ни разу не проверили, %'][j],color=navy,pad=12,weight='bold',fontsize=12)
    ax.tick_params(length=0,pad=7,colors=navy,labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DDE4E7')
    for sp in ax.spines.values():sp.set_visible(False)
    ax.axhline(5,ls='--',color='#8190a0',lw=1)
    for i,(s,c) in enumerate(zip(['11','23','37'],colors)):
        y=[]
        for p in ('native','h1','h8'):
            y.append(col(s,p,'C','late_useful')-col(s,p,'B','late_useful') if j==0 else col(s,p,'B','miss'))
        ax.plot(np.arange(3)+.025*(i-1),y,color=c,marker=['o','s','^'][i],lw=2,ms=6)
fig.legend(handles=[Line2D([],[],color=c,lw=2,marker=m,label='Сеть '+s) for c,m,s in zip(colors,['o','s','^'],['11','23','37'])]+
           [Line2D([],[],color='#8190a0',ls='--',label='Порог плана (5 п.п. или 5%)')],ncol=4,loc='lower center',frameon=False,bbox_to_anchor=(.5,.018),fontsize=10)
fig.savefig('results/bias.png',dpi=150)
print(matplotlib.__version__)
