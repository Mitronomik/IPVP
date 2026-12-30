from model import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
fig,(ax,bx)=plt.subplots(1,2,figsize=(13.6,5.25),gridspec_kw={'width_ratios':[1.22,1]})
fig.subplots_adjust(left=.066,right=.95,bottom=.22,top=.75,wspace=.27)
navy='#142d48';gray='#45596e'
fig.text(.053,.91,'Сеть научилась использовать запись, но ошибалась при её выборе',fontsize=18,weight='bold',color=navy)
fig.text(.053,.838,'D-invest-39   /   Пять стартов на условие, исходный словарь меток',fontsize=12,color=gray)
ax.set_title('Вес записи текущего мира',fontsize=14,fontweight='bold',loc='left',pad=10,color=navy)
ax.axhline(.5,color=gray,linestyle='--',linewidth=1)
ax.text(477,.511,'Равные веса',ha='right',color=gray,fontsize=9)
for a,col,label,y in [('Read','#116990','С заданными примерами',.45),('Free','#b84c2a','Свободное обучение',.383)]:
    z=rows('reading')
    val=np.array([[float(r['mean']) for r in z if r['lex']=='old' and r['arm']==a and int(r['seed'])==s] for s in SEEDS])
    x=np.arange(0,481,20)
    ax.fill_between(x,val.min(0),val.max(0),color=col,alpha=.12)
    ax.plot(x,val.mean(0),color=col,linewidth=2.7,label=label)
    ax.text(476,y,f'{100*val[:,-1].mean():.1f}%'.replace('.',','),color=col,ha='right',weight='bold')
ax.set(xlim=(0,480),xticks=np.arange(0,481,80),ylim=(.35,.8),yticks=np.arange(.4,.81,.1),xlabel='Шаг обучения')
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(loc='upper right',frameon=False,fontsize=10)
ax.grid(axis='y',alpha=.25)
bx.set_title('Полностью решённые конфликты',fontsize=14,fontweight='bold',loc='left',pad=10,color=navy)
for j,(arm,label) in enumerate([('Read','С заданными примерами'),('Free','Свободное обучение')]):
    data=[r for r in rows('interventions') if r['lex']=='old' and r['arm']==arm]
    bx.text(0,4-j*2.7,label,color=navy,weight='bold',fontsize=11)
    for k,(mode,col,txt) in enumerate([('own','#7f4645','Свой выбор'),('key','#12826f','Верная запись задана')]):
        v=np.mean([float(r['Joint']) for r in data if r['mode']==mode])
        y=3.35-2.7*j-k
        bx.barh(y,1,height=.37,color='#edf1f5')
        bx.barh(y,v,height=.37,color=col)
        bx.text(.014,y,txt,va='center',color='white' if v>.5 else col,fontsize=10)
        bx.text(1.02,y,f'{v*100:.1f}%'.replace('.',','),color=col,weight='bold',va='center',fontsize=11)
bx.set(xlim=(0,1.18),ylim=(-1.15,4.55),xticks=[],yticks=[])
for axis in [ax,bx]:
    axis.spines[:].set_visible(False);axis.tick_params(length=0,pad=6,colors=gray)
fig.text(.053,.05,'Полосы слева показывают разброс стартов. Справа меняется только чтение на контрольном шаге. Веса сети заморожены.',fontsize=10,color=gray)
fig.savefig('results/overview.png',dpi=140)
