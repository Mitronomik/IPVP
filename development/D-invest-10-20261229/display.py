"""Descriptive decomposition after the registered decision. No new inferences or policies."""
from model import *
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
data=rows('periods')
summary=rows('summary')
def avg(source,m,k):
    return float(np.mean([float(r[k]) for r in source if r['method']==m]))
out=[]
for p in BASE+TEST:
    pp=[r for r in data if int(r['period'])==p]
    av=avg(pp,'own','available');hit=avg(pp,'own','hit')
    flash=avg(pp,'own','flash')
    out.append(dict(period=p,available=av,unavailable=1-av,hit=hit,available_miss=av-hit,
              conditional_hit=hit/av,flash=flash,skip=avg(pp,'skip','hit'),rule=avg(pp,'interval','hit'),
              replay=avg(pp,'replay','hit'),bayes=avg(pp,'bayes','hit'),accuracy=avg(pp,'own','accuracy'),
              acc0=avg(pp,'own','acc0'),acc1=avg(pp,'own','acc1')))
    print(p,*(round(v,5) for v in list(out[-1].values())[1:]))
write('coverage',out)
teal='#00786f';red='#b24819';blue='#52689c';ink='#19324d';muted='#dae2ee'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':10})
fig,axs=plt.subplots(1,2,figsize=(13.5,5.6),gridspec_kw={'width_ratios':[1,1.3]})
fig.subplots_adjust(left=.18,right=.98,top=.75,bottom=.22,wspace=.25)
fig.text(.032,.908,'Одна проверка между привычными наблюдениями',fontsize=19,weight='bold')
for ax in axs:
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
ax=axs[0]
ax.set_title('Верный вывод о событии',loc='left',pad=14,weight='bold',color=ink)
methods=['bayes','own','interval','replay','skip','bright','old']
labels=['Байесовский расчёт','Сеть выбора времени','Последний интервал','Повтор расписания','Случайно без вспышки','Сеть поиска сигнала','Прежние проверки']
rates=[avg(summary,k,'accuracy') for k in methods]
ax.set_xlim(0,1.10)
ax.barh(range(len(rates)),rates,color=[blue,teal,blue,blue,blue,red,red],height=.62)
ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis()
ax.set_xticks([]);ax.axvline(.5,ls='--',c=ink,alpha=.6)
for i,v in enumerate(rates):ax.text(v+.025,i,f'{v*100:.1f}%'.replace('.',','),va='center',weight='bold')
ax=axs[1]
ax.set_title('Выбор времени по скрытому периоду',loc='left',pad=14,weight='bold',color=ink)
base=np.zeros(9);x=np.arange(9)
for k,c,lab in [('hit',teal,'Полезная проба'),('available_miss',red,'Упущенная возможность'),('unavailable',muted,'Нет подходящего момента')]:
    v=np.array([r[k] for r in out])
    ax.bar(x,v,bottom=base,color=c,label=lab,width=.70)
    base+=v
    if k=='hit':
        for i,u in enumerate(v):ax.text(i,u-.046,f'{u*100:.0f}%',color='white',ha='center',va='center',fontsize=9,weight='bold')
ax.axvline(5.5,c=ink,ls='--');ax.set_ylim(0,1)
ax.set_xticks(x,[r['period'] for r in out]);ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.text(.30,-.14,'Знакомые периоды',ha='center',transform=ax.transAxes)
ax.text(.82,-.14,'Новые',ha='center',transform=ax.transAxes)
ax.legend(loc='upper right',bbox_to_anchor=(1.03,-.21),frameon=False,ncol=3,fontsize=8,columnspacing=.8,handlelength=1)
fig.text(.032,.076,'Слева — среднее по шести знакомым периодам. В обоих графиках учтены все пары миров.\nТри инициализации сети, по 4096 пар на период.',fontsize=9)
fig.savefig('results/one-check.png',dpi=155)
