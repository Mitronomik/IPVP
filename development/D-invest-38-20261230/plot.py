from model import rows,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
data=rows('conflict_breakdown')
fig,axs=plt.subplots(1,2,figsize=(12,5.1),sharey=True)
fig.subplots_adjust(left=.085,right=.97,bottom=.22,top=.75,wspace=.10)
fig.text(.065,.918,'Когда нужно отложить старый вывод',size=20,weight='bold',color='#142e46')
fig.text(.065,.847,'Доля выборов прежнего источника, когда новый кандидат отличается от него',size=12,color='#435768')
for ax,arm,title,col in zip(axs,['S','MS'],['Только внутренняя память','С внешним журналом ошибок'],['#12658d','#9d482b']):
    x=np.arange(4);names=['G','B','Stay','Return']
    y=np.array([[float(r['old']) for r in data if r['mode']=='Conflict' and r['order']=='other' and r['arm']==arm and r['branch']==n] for n in names])
    ax.axvspan(.5,2.5,color='#ffecc9',alpha=.76)
    ax.plot(x,y,color=col,alpha=.17,linewidth=1.3)
    ax.plot(x,y.mean(1),color=col,marker='o',ms=7,lw=2.8)
    for i,v in enumerate(y.mean(1)):
        ax.annotate(f'{100*v:.1f}%'.replace('.',','),(i,v),xytext=(0,10),textcoords='offset points',ha='center',color=col,weight='bold',bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=.65))
    ax.set(ylim=(0,1.15),xlim=(-.28,3.28),xticks=x,xticklabels=['A всегда','B после\n2 успехов','B после\n3 успехов','A снова'])
    ax.set_title(title,fontsize=13,loc='left',pad=8,fontweight='bold',color='#223749')
    ax.tick_params(length=0,pad=6,colors='#40596a')
    ax.set_yticks(np.arange(0,1.01,.25));ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y',color='#64788b',alpha=.2);ax.spines[:].set_visible(False)
    ax.text(1.5,.075,'В B прежний выбор\nдолжен исчезнуть',ha='center',color='#6e4a0d',fontsize=10)
fig.text(.065,.04,'D-invest-38   /   Conflict     •     Тонкие линии — 5 стартов, жирная — среднее. Четыре сравнимые пробы в разных ветвях.',fontsize=10,color='#435768')
fig.savefig('results/overview.png',dpi=150)
