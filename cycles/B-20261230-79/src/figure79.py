"""Weights and the actual effect of disconnecting each memory."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from matplotlib.ticker import PercentFormatter

out = Path(__file__).resolve().parents[1]/'results'
d = pd.read_csv(out/'timing.csv')
d = d.query("panel=='confirm' and tag=='net' and step>=37 and scene in ['source','price']")
b = pd.read_csv(out/'bootstrap.csv').query("panel=='confirm'").set_index('metric')
ink,valid,stale = '#172F49','#037B72','#BC431F'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,
                     'ytick.color':ink,'font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#BDCBD6'})
fig,(ax,bx) = plt.subplots(1,2,figsize=(12,5.6))
fig.subplots_adjust(left=.071,right=.964,bottom=.245,top=.75,wspace=.31)
fig.text(.035,.905,'№ 79   /   Полезная память помогает, устаревшая всё ещё мешает',
         size=19,weight='bold')
fig.text(.036,.837,'Подтверждающая выборка   •   8 сетей   •   128 независимых линий   •   64 проверки на серию',size=12)
ax.set_title('Вес ранней записи в решении',loc='left',pad=14,weight='bold')
for good,color,label in [(True,valid,'Актуальная'),(False,stale,'Устаревшая')]:
    y=d.g_s.where((d.scene=='source')==good,d.g_p).groupby(d.step).mean()
    ax.plot(y.index,y,color=color,lw=3,label=label)
ax.set(xlim=(37,64),xticks=[37,41,45,49,53,57,61,64],ylim=(0,.50),xlabel='Шаг серии')
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.legend(ncol=2,frameon=False,loc='lower center')
ax.grid(axis='y',color='#DDE6EB')
bx.set_title('Изменение точности, п. п.',loc='left',pad=14,weight='bold')
bx.axvspan(-9,-3,color='#FCEDE7')
bx.axvline(-3,color=stale,ls='--',lw=1)
bx.axvline(0,color=ink,lw=1)
for i,(scene,title) in enumerate([('source','Вернулась надёжность'),('price','Вернулась цена ошибки')]):
    y=4-2*i
    bx.text(-8.6,y+.47,title,weight='bold',size=11)
    for k,s,col in [('gain',1,valid),('harm',-1,stale)]:
        row=b.loc[scene+'_'+k]*100
        x=row['mean']*s
        bx.barh(y,x,color=col,height=.37)
        bx.plot([row.low*s,row.high*s],[y,y],color=ink,lw=2,marker='|',ms=9)
        bx.text(x/2,y-.5,f'{x:+.2f}'.replace('.',','),color=col,ha='center',weight='bold')
bx.set(xlim=(-9,10),ylim=(.85,5),yticks=[],xticks=[-9,-6,-3,0,3,6,9],xlabel='Порог допустимого вреда  −3 п. п.')
bx.spines['left'].set_visible(False)
fig.text(.035,.092,'Слева — среднее двух частичных возвратов. Справа — эффект каждой записи относительно её отключения',size=10.6)
fig.text(.035,.048,'на шагах 37–64. Сравнивается свой компонент решения для каждой записи. Отрезки показывают 95% парные интервалы.',size=10.6)
fig.savefig(out/'figure.png',dpi=165)
