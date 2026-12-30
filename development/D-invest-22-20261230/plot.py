from prior.model import rows
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#19344d','axes.labelcolor':'#19344d','xtick.color':'#19344d','ytick.color':'#19344d'})
fig,(ax,bx)=plt.subplots(1,2,figsize=(13,6.1))
fig.subplots_adjust(top=.72,bottom=.22,left=.067,right=.94,wspace=.55)
fig.text(.035,.9,'D-invest-22    |    На что ушли 40 наблюдений',size=21,weight='bold')
fig.text(.035,.813,'63 гипотезы и возможность отказаться от всех. Сравнение на одних и тех же 288 парах групп.',size=13)
colors={'N':'#006e70','Greedy':'#3651aa'}
for k,title in zip(['N','Greedy'],['По прогнозу пользы проверки','По текущей оценке стратегии']):
    x=[float(r['tested']) for r in rows('stages') if r['k']=='63' and r['policy']==k and r['plus']=='0']
    y=[float(r['tested']) for r in rows('stages') if r['k']=='63' and r['policy']==k and r['plus']=='1']
    z=np.mean([x,y],0)
    ax.plot(range(1,9),z,label=title,color=colors[k],lw=2.8,marker='o')
    ax.text(8.22,z[-1],f'{z[-1]:.2f}'.replace('.',','),color=colors[k],weight='bold',va='center')
ax.set_xlim(.7,9.3);ax.set_ylim(0,8.5);ax.set_xticks(np.arange(1,9));ax.set_yticks(range(0,9,2))
ax.set_title('Сколько гипотез уже проверено',loc='left',size=13,weight='bold',pad=12)
ax.legend(frameon=False,loc='upper left',fontsize=10)
ax.set_xlabel('Порции по 5 наблюдений',labelpad=9)
ax.grid(axis='y',color='#d5dee6')
modes=['Greedy','One','Fixed4','N','Equal','Replay']
names=['Текущая оценка','Один кандидат','Четверо поровну','Прогноз пользы','Восемь поровну','Чужой план']
z=[float(next(r['net'] for r in rows('summary') if r['k']=='63' and r['policy']==k)) for k in modes]
bx.barh(np.arange(len(z)),z,height=.54,color=[colors.get(k,'#97aabd') for k in modes])
bx.set_yticks(np.arange(len(z)),names);bx.invert_yaxis()
bx.set_xlim(-.025,.032);bx.set_xticks([]);bx.axvline(0,color='#304457',lw=.8)
bx.set_title('Прибыль после оплаты проверок',loc='left',size=13,weight='bold',pad=12)
for i,v in enumerate(z):
    bx.text(v+(.0008 if v>=0 else -.0008),i,f'{v:+.4f}'.replace('.',','),ha='left' if v>=0 else 'right',va='center',weight='bold',size=10)
for axis in [ax,bx]:
    axis.tick_params(length=0,pad=6)
    for s in axis.spines.values():s.set_visible(False)
fig.text(.035,.055,'Среднее по 12 блокам и пяти инициализациям. В половине групп доступна одна прибыльная стратегия, в остальных прибыльных нет.',size=10)
fig.savefig('results/budget.png',dpi=155)
