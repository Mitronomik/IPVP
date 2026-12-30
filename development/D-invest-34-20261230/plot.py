"""Only frozen summaries. Panel two is explicitly exploratory."""
from sim import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#172F47';green='#007961';amber='#BE4B1E';slate='#597693'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11})
fig,(a,b)=plt.subplots(1,2,figsize=(14,6))
fig.subplots_adjust(left=.07,bottom=.245,right=.965,top=.72,wspace=.25)
fig.text(.04,.91,'D-invest-34    /    Сеть уходит от ненадёжного прибора. Куда она переходит?',size=17,weight='bold')
fig.text(.04,.83,'Основной тест   •   768 наборов условий   •   5 обученных моделей   •   Каждый запасной прибор исправен в одной из двух ветвей',size=11.5)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d9e3eb')
    ax.set(ylim=(0,111),yticks=np.arange(0,101,20))
a.set_title('Выбор источника после скрытой смены, %',loc='left',size=12.8,pad=15,weight='bold')
b.set_title('Отказ от прибора на следующем шаге, %',loc='left',size=12.8,pad=15,weight='bold')
for key,v,color,desc in [('native','old',amber,'Сеть — старый'),('native','live',green,'Сеть — исправный'),('cycle','live',slate,'Правило — исправный')]:
    r=[z for z in rows('curves') if z['panel']=='Main' and z['method']==key and int(z['relative'])>=0]
    a.plot(range(32),[100*float(z[v]) for z in r],color=color,lw=2.7,linestyle='--' if key=='cycle' else '-',label=desc)
a.set(xlim=(0,31),xticks=[0,5,10,15,20,25,31],xlabel='Такты после смены')
a.legend(loc='upper right',bbox_to_anchor=(1,.76),frameon=True,fontsize=9.7)
r=[z for z in rows('loss_summary') if z['panel']=='Main' and z['scope']=='all']
for dx,k,c,label in [(-.17,'actual_leave',amber,'Потеря показана'),(.17,'masked_leave',slate,'Потеря скрыта')]:
    y=[100*int(z[k])/int(z['n']) for z in r]
    b.bar(np.arange(2)+dx,y,width=.31,color=c,label=label)
    for i,value in enumerate(y):
        b.text(i+dx,value+2.5,('%.1f'%value).replace('.',','),ha='center',color=c,weight='bold')
b.set(xticks=[0,1],xticklabels=['Старый прибор','Запасной прибор'],xlim=(-.6,1.6))
b.legend(loc='upper right',ncol=2,fontsize=9.5,frameon=False)
fig.text(.04,.11,'Слева правило переходит к следующему прибору по кругу после каждой потери. Кривые усреднены по ветвям со сменой.',size=11)
fig.text(.04,.052,'Справа дополнительный тест. В каждой точке отдельно заменяли одну потерю на успех при той же истории и показании.',size=11)
fig.savefig('results/overview.png',dpi=150)
