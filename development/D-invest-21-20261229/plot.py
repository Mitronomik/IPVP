from prior.model import rows
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#19344d','axes.labelcolor':'#19344d','xtick.color':'#19344d','ytick.color':'#19344d'})
data=[r for r in rows('policies') if int(r['n'])==10]
def get(k,p,col):
    return float(next(r[col] for r in data if int(r['k'])==k and r['policy']==p))*100
fig,axes=plt.subplots(1,2,figsize=(12,5.9))
fig.subplots_adjust(top=.695,bottom=.225,left=.075,right=.975,wspace=.27)
fig.text(.04,.905,'D-invest-21    |    Как часто сеть принимает верное решение',size=19,weight='bold')
for i,(c,t) in enumerate([('#187773','Оставить ноль, если все убыточны'),('#3256aa','Выбрать прибыльную стратегию, если она есть')]):
    x=.04+i*.433
    fig.text(x,.816,'●',color=c,size=15)
    fig.text(x+.023,.818,t,size=12)
for ax,t,labs,points in zip(axes,['Пять активных соперников','Новая сеть при расширении выбора'],
         [['D-invest-20','D-invest-21','D-invest-21\nбез перепроверки'],['1 соперник','5 соперников','63 соперника']],
         [[(5,'D20'),(5,'N'),(5,'immediate')],[(1,'N'),(5,'N'),(63,'N')]]):
    for dx,key,c in [(-.185,'correct_minus','#187773'),(.185,'correct_plus','#3256aa')]:
        xx=np.arange(3)+dx
        yy=[get(k,p,key) for k,p in points]
        ax.bar(xx,yy,width=.34,color=c,zorder=3)
        for x,y in zip(xx,yy):ax.text(x,y+2,f'{y:.1f}'.replace('.',','),ha='center',weight='bold',size=11,color=c)
    ax.set_xticks(np.arange(3),labs,fontsize=10.5)
    ax.set_ylim(0,110);ax.set_yticks(range(0,101,25),[str(i)+'%' for i in range(0,101,25)])
    ax.grid(axis='y',color='#d5dee6')
    ax.tick_params(length=0,pad=5)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.set_title(t,loc='left',size=13,weight='bold',pad=10)
fig.text(.04,.05,'384 пары групп × 5 инициализаций. Сначала 10 пар эпизодов, затем по запросу ещё 40 для одного соперника и лидера.',size=10)
fig.savefig('results/choices.png',dpi=165)
