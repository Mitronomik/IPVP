from env import rows,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#172F47';green='#007961';amber='#BE4B1E';slate='#597693'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11})
fig,(a,b)=plt.subplots(1,2,figsize=(13.2,5.9),gridspec_kw={'width_ratios':[1.1,1]})
fig.subplots_adjust(left=.16,bottom=.23,right=.96,top=.75,wspace=.31)
fig.text(.04,.915,'D-invest-31    /    Сеть научилась ждать, но часто платила за ненужную страховку',size=16.5,weight='bold')
fig.text(.04,.84,'Новые траектории сети № 11 со скрытым улучшением мира. Пять обученных модулей видели одни и те же 3 072 потока.',size=11.5)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
a.grid(axis='x',color='#d9e3eb')
a.set_title('Доля пропущенных улучшений, %',loc='left',size=13,pad=15,weight='bold')
q={r['policy']:r for r in rows('summary') if r['panel']=='new11'}
names=['None','FullFirst','Preview30','Clock','Full','Rule','Timer']
labels=['Без модуля','Только первая пауза','Модуль D30','Только календарь','Новый модуль','Точное правило','Таймер']
values=[100*int(q[p]['missed'])/int(q[p]['n']) for p in names]
rect=a.barh(np.arange(7)[::-1],values,height=.6,color=[slate]*4+[green,ink,ink])
a.bar_label(rect,labels=[('%.2f'%v).replace('.',',') for v in values],padding=4,size=10)
a.set(xlim=(0,5.35),ylim=(-.6,6.6),yticks=np.arange(7)[::-1],yticklabels=labels,xticks=range(6))
b.set_title('Когда сеть заказывала проверку',loc='left',size=13,pad=15,weight='bold')
for i,(k,n,title) in enumerate([(652,690,'Из всех случаев угрозы'),(652,3474,'Из всех оплаченных заказов')]):
    y=1-i
    b.barh(y,1,height=.14,color='#dee6ed')
    b.barh(y,k/n,height=.14,color=green if i==0 else amber)
    b.text(0,y+.18,title,size=11,weight='bold')
    b.text(0,y-.28,('%.1f'% (100*k/n)).replace('.',',')+'%',size=18,color=green if i==0 else amber,weight='bold')
    b.text(.26,y-.26,f'{k} из {n:,}'.replace(',',' ')+' в момент угрозы',size=10.5)
b.set(xlim=(0,1.04),ylim=(-.54,1.58),xticks=[],yticks=[])
fig.text(.04,.103,'Угроза — состояние, из которого базовая политика сама никогда не возобновит поиск. Пропуск — отсутствие покупок с момента улучшения.',size=10)
fig.text(.04,.052,'В правой части подсчитаны пары «поток × обученный модуль». Среди 3 474 заказов 1 931 не привёл к дополнительной покупке.',size=10)
fig.savefig('results/overview.png',dpi=150)
