from model import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
fig,(ax,bx)=plt.subplots(1,2,figsize=(13.8,5.4),gridspec_kw={'width_ratios':[1.10,1]})
fig.subplots_adjust(left=.07,right=.95,bottom=.22,top=.75,wspace=.31)
navy='#142d48';gray='#45596e'
fig.text(.058,.912,'Как прямой градиент критика менял работу памяти',fontsize=20,weight='bold',color=navy)
fig.text(.058,.835,'D-invest-40   /   Полностью свободное обучение, исходные метки, пять пар стартов',fontsize=12,color=gray)
ax.set_title('Вес записи текущего мира',fontsize=14,fontweight='bold',loc='left',pad=10,color=navy)
bx.set_title('Выбор надёжного источника',fontsize=14,fontweight='bold',loc='left',pad=10,color=navy)
ax.axhline(.5,color=gray,linestyle='--',linewidth=1)
ax.text(460,.525,'Равные веса',ha='right',color=gray,fontsize=9)
for a,col,label,y,shift in [('Free','#a85031','Обычное обучение',.35,-.18),('FreeCut','#00776e','Градиент к доступу отключён',.94,.18)]:
    z=rows('reading')
    val=np.array([[float(r['mean']) for r in z if r['lex']=='old' and r['arm']==a and int(r['seed'])==s] for s in SEEDS])
    x=np.arange(0,481,20)
    ax.fill_between(x,val.min(0),val.max(0),color=col,alpha=.17)
    ax.plot(x,val.mean(0),color=col,linewidth=2.7,label=label)
    ax.text(476,y,f'{100*val[:,-1].mean():.1f}%'.replace('.',','),color=col,ha='right',weight='bold')
    row=next(r for r in rows('summary') if r['lex']=='old' and r['arm']==a)
    for j,key in enumerate(['AAA','ABBchange','ABA']):
        v=float(row[key]);x0=j+shift
        bx.bar(x0,v,width=.33,color=col)
        bx.text(x0,v+.028,f'{100*v:.1f}%'.replace('.',','),color=col,ha='center',weight='bold',fontsize=10)
ax.set(xlim=(0,480),xticks=np.arange(0,481,80),ylim=(.25,1.02),yticks=np.arange(.3,1.01,.1),xlabel='Шаг обучения')
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.legend(loc='lower left',frameon=False,fontsize=9,ncol=2,bbox_to_anchor=(-.02,-.018))
bx.set(ylim=(0,1.14),xticks=[0,1,2],xticklabels=['Стабильный\nмир A','Смена\nисточника в B','Возврат\nв мир A'],yticks=[])
for axis in [ax,bx]:
    axis.spines[:].set_visible(False);axis.tick_params(length=0,pad=6,colors=gray)
ax.grid(axis='y',alpha=.22)
fig.text(.058,.043,'Слева полоса показывает разброс стартов. Справа измерены последние три шага A, последние два шага B и первый шаг возврата.',fontsize=10,color=gray)
fig.savefig('results/overview.png',dpi=145)
