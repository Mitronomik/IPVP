"""Descriptive visualization of frozen Main data. No model calls."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def mainrows(name):
    with open(f'results/{name}.csv') as f:
        return [r for r in csv.DictReader(f) if r['panel']=='Main']
curves=mainrows('curves')
pol={r['method']:r for r in mainrows('policy_means')}
navy,sea,amber,grey='#182f49','#007b71','#c05125','#536782'
plt.rcParams.update({'text.color':navy,'xtick.color':grey,'ytick.color':grey,
                     'axes.labelcolor':grey,'font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c3d1db'})
fig,(a,b)=plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[1.4,1]})
fig.subplots_adjust(left=.065,bottom=.24,right=.96,top=.715,wspace=.42)
fig.text(.032,.93,'ИПВП-D    /    D-INVEST-35                                      ОСНОВНАЯ СЕРИЯ    •    5 СЕТЕЙ    /    384 СЦЕНАРИЯ',size=10,weight='bold',color=sea)
fig.text(.032,.84,'При тех же расходах можно вдвое чаще находить прямой источник',size=22,weight='bold')
for ax,title in [(a,'Прямой источник среди всех действий'),(b,'Среди оплаченных запросов')]:
    ax.set_title(title,fontsize=14,loc='left',pad=17,weight='bold',color=navy)
    ax.set_axisbelow(True)
a.grid(axis='y',color='#e0e7eb')
a.axvline(0,color=grey,ls='--',lw=1)
for m,label,c in [('cycle','Смена после потери',sea),('D34','D34',grey),('D35','D35',amber)]:
    rows=[r for r in curves if r['method']==m]
    a.plot([int(r['relative']) for r in rows],[float(r['live']) for r in rows],label=label,color=c,lw=2.4)
a.set(xlim=(-12,27),ylim=(0,1.02),xticks=[-12,-6,0,6,12,18,24],xlabel='Такты относительно скрытой смены')
a.yaxis.set_major_formatter(PercentFormatter(1))
a.legend(loc='lower left',ncol=3,fontsize=10,frameon=False,borderpad=.15)
b.set(xlim=(0,1),ylim=(-.6,2.65),yticks=[2,1,0],yticklabels=['По кругу*','D35','Случайно*'])
b.tick_params(axis='y',length=0)
b.xaxis.set_major_formatter(PercentFormatter(1))
b.grid(axis='x',color='#e0e7eb')
for i,m,c in [(2,'paid_cycle',sea),(1,'native',amber),(0,'paid_uniform',grey)]:
    v=float(pol[m]['live_count'])/float(pol[m]['buy_count'])
    b.barh(i,v,color=c,height=.56)
    b.text(v+.025,i,('%.1f'% (v*100)).replace('.',',')+'%',va='center',weight='bold',color=c,fontsize=14)
b.set_xlabel('Последние 16 тактов после смены')
fig.text(.032,.08,'Слева правило смены прибора проверяет каждый такт. Справа все три политики платят за одни и те же 182 340 запросов.',color=grey,fontsize=11)
fig.text(.032,.035,'* Дополнительный анализ с расписанием D35. Переход по кругу происходит только после потери на оплаченном запросе.',color=grey,fontsize=11)
fig.savefig('results/overview.png',dpi=155,facecolor='white')
