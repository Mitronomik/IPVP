"""Generate the figure from frozen CSV tables."""
from world import rows,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#172F47';green='#007961';amber='#BE4B1E';slate='#597693'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11})
fig,(a,b)=plt.subplots(1,2,figsize=(14,6))
fig.subplots_adjust(left=.07,bottom=.24,right=.97,top=.72,wspace=.25)
fig.text(.04,.91,'D-invest-33    /    Когда сети стоит перепроверять свой прогноз?',size=18,weight='bold')
fig.text(.04,.83,'Основной тест   •   4 608 наборов условий   •   5 обученных моделей   •   При полученном показании все решения верны',size=12)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d9e3eb')
    ax.set(ylim=(0,110),yticks=np.arange(0,101,20))
a.set_title('Доля покупок проверки, %',loc='left',size=13,pad=14,weight='bold')
b.set_title('Оба решения верны при цене 0,4, %',loc='left',size=13,pad=14,weight='bold')
x=[.1,.2,.4,.8,1.2]
vals={float(r['fee']):100*float(r['probe']) for r in rows('summary') if r['panel']=='Main' and r['method']=='native'}
y=[vals[i] for i in x]
a.plot(x,y,'-',lw=2.7,color=green)
for i,(xx,yy) in enumerate(zip(x,y)):
    a.scatter(xx,yy,s=60,c='white' if i in (1,3) else green,edgecolors=green,linewidths=2,zorder=3)
    a.text(xx,yy+5,('%.1f'%yy).replace('.',','),ha='center',color=green,weight='bold')
a.set(xlabel='Цена проверки',xticks=x,xticklabels=[str(v).replace('.',',') for v in x],xlim=(0,1.31))
a.text(.52,88,'Пустые круги — цены,\nкоторых не было в обучении',fontsize=10,color=slate,va='top')
mid=next(r for r in rows('tests') if r['panel']=='Main' and r['test']=='price.pair')
for j,key in enumerate(['11','23','37','41','53']):
    v=60+100*float(mid['s'+key]);color=green if v>60 else amber
    b.bar(j,v,color=color,width=.68)
    b.text(j,v+3,('%.1f'%v).replace('.',','),ha='center',weight='bold',color=color)
b.axhline(60,color=ink,linestyle='--',linewidth=1.3)
b.set(xticks=range(5),xticklabels=['11','23','37','41','53'],xlabel='Номер инициализации')
b.text(-.3,96,'Порог 60% преодолели 2 модели из 5',weight='bold')
fig.text(.04,.106,'Пара при цене 0,4 засчитывается, если сеть сразу берёт резерв при исходно закрытом плане и проверяет исходно открытый.',size=11)
fig.text(.04,.047,'Все модели использовали одни и те же сценарии. Линия слева соединяет измеренные значения.',color=slate,size=10)
fig.savefig('results/overview.png',dpi=155)
