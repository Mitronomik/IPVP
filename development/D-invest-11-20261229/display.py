"""Descriptive averages across the three fixed networks, after the decisions."""
from model import *
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
teal='#007b71';orange='#be511c';ink='#162f4b';blue='#526bad';grey='#637285'
plt.rcParams.update(dict(zip(['text.color','axes.labelcolor','xtick.color','ytick.color'],[ink]*4)))
def avg(rr,field):return np.mean([float(r[field]) for r in rr])
r=rows('timeline')
curve=[]
for b in (0,1):
    for m in ['own','absolute','hold']:
        for t in range(1,25):
            z=[v for v in r if v['switch']==str(b) and v['method']==m and v['step']==str(t)]
            assert len(z)==3
            curve.append(dict(switch=b,method=m,step=t,**{j:avg(z,j) for j in ('select','accuracy','logloss','positive','move')}))
write('mean_curve',curve)
def meanplot(m):return [z['select'] for z in curve if z['switch']==1 and z['method']==m]
allrows=rows('single')
table=[]
for k in range(1,5):
    for m in sorted(set(v['method'] for v in allrows)):
        z=[v for v in allrows if v['world']==str(k) and v['method']==m]
        table.append(dict(world=k,method=m,**{j:avg(z,j) for j in list(z[0])[3:]}))
write('means',table)
fig,axs=plt.subplots(1,2,figsize=(13.5,5.75),gridspec_kw={'width_ratios':[1,1.36]})
fig.subplots_adjust(left=.162,right=.971,top=.75,bottom=.22,wspace=.31)
fig.text(.032,.908,'Оба прибора говорят «да» в 50% случаев. Какой выбрать?',fontsize=18,weight='bold',color=ink)
for ax in axs:
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
ax=axs[0]
ax.set_title('Выбор полезного прибора',loc='left',pad=17,weight='bold',fontsize=12,color=ink)
m=['bayes','absolute','own','shuffle','bright','uniform']
labels=['Байесовский расчёт','Простое правило','Сеть','Перемешаны ответы¹','Сеть поиска «да»','Случайный выбор']
v=[next(i['select'] for i in table if i['world']==1 and i['method']==key) for key in m]
ax.barh(range(6),v,color=[blue,orange,teal,grey,grey,grey],height=.62)
ax.set_yticks(range(6),labels);ax.set_xticks([]);ax.set_xlim(0,1.19);ax.invert_yaxis()
for i,y in enumerate(v):ax.text(y+.025,i,f'{y*100:.1f}%'.replace('.',','),va='center',weight='bold')
ax=axs[1]
ax.set_title('Выбор нового полезного прибора после смены ролей',loc='left',pad=17,weight='bold',fontsize=12,color=ink)
for method,color,label in [('own',teal,'Сеть'),('absolute',orange,'Простое правило'),('hold',grey,'Сохранить выбор')]:
    ax.plot(range(1,25),meanplot(method),lw=2.7,c=color,label=label,marker='o',ms=3.5)
ax.set_ylim(0,1);ax.set_xlim(1,24);ax.set_xticks([1,4,8,12,16,20,24]);ax.set_yticks([0,.25,.5,.75,1])
ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',color='#d9e3ea')
ax.set_xlabel('Шаг после смены',labelpad=7)
ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.21),fontsize=9)
fig.text(.03,.07,'¹ В памяти планировщика истина сдвинута на один шаг.\nСредние по трём сетям, по 24 наблюдения в памяти.',size=9)
fig.savefig('results/equal-signal.png',dpi=150)
