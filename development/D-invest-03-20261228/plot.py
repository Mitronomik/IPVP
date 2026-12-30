import csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
def read(n):return list(csv.DictReader(open('results/'+n+'.csv')))
rows=read('terminal')
start={int(r['seed']):r for r in read('frozen') if r['world']=='0'}
ink='#19324a';grey='#63758b';green='#007766';red='#bb4b18'
fig,axs=plt.subplots(1,2,figsize=(12,5.9))
fig.subplots_adjust(left=.085,right=.96,top=.75,bottom=.22,wspace=.31)
fig.text(.032,.91,'Удалось ли исправить переплату за информацию?',weight='bold',size=19,color=ink)
fig.text(.032,.833,'Исходная среда   /   каждый кружок — один прогон   /   ромб — медиана пяти прогонов',color=ink,size=12)
for ax in axs:
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#d9e3ea')
    ax.set(ylim=(-.5,2.5),yticks=[2,1,0],yticklabels=['Сеть 11','Сеть 23','Сеть 37'])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,colors=ink)
for y,seed in zip([2,1,0],[11,23,37]):
    for ax,key,scale in zip(axs,['p048','saved'],[100,10000]):
        if key=='p048':
            ax.plot(float(start[seed][key])*scale,y,'|',markersize=30,mew=3,color=grey)
        for method,color,dy in [('direct',red,.165),('critic',green,-.165)]:
            v=[float(r[key])*scale for r in rows if r['method']==method and int(r['seed'])==seed and r['world']=='0']
            ax.scatter(v,y+dy+np.linspace(-.08,.08,5),s=35,color=color,alpha=.55)
            ax.scatter(np.median(v),y+dy,s=78,marker='D',edgecolors='white',linewidth=1,zorder=3,color=color)
axs[0].axvline(50,color=grey,ls=':',lw=1.5)
axs[0].set_title('Выбор B при цене 0,048',color=ink,weight='bold',pad=10)
axs[0].set(xlim=(-2,102),xticks=[0,25,50,75,100])
axs[0].set_xlabel('Вероятность пробы, %',color=ink,labelpad=10)
axs[1].axvline(0,color=ink,lw=1)
axs[1].set_title('Экономия на всех 41 ценах',color=ink,weight='bold',pad=10)
axs[1].set_xlabel('Снижение стоимости на 10 000 серий¹',color=ink,labelpad=10)
fig.legend(handles=[Line2D([],[],marker=m,linestyle='',color=c,label=l,ms=9) for c,l,m in [(grey,'До обучения (слева)','|'),(red,'Прямая адаптация','o'),(green,'С оценкой последствий','o')]],ncol=3,loc='lower center',bbox_to_anchor=(.5,.052),frameon=False,labelcolor=ink)
fig.text(.03,.022,'¹ Показана разность до и после обучения. Отрицательные значения означают дополнительные потери.',color=grey,size=10)
fig.savefig('results/correction.png',dpi=150)
print(matplotlib.__version__)
