"""Descriptive plots from the saved tables only."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import rows,np
ink='#172F47';green='#007961';amber='#BE4B1E';slate='#597693'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11})
fig,(a,b)=plt.subplots(1,2,figsize=(13,6.1),gridspec_kw={'width_ratios':[1,1.3]})
fig.subplots_adjust(left=.095,bottom=.24,right=.96,top=.75,wspace=.31)
fig.text(.045,.91,'D-invest-30    /    Единственная возможность пересмотра возникла слишком рано',size=17,weight='bold')
fig.text(.045,.84,'В специальном тесте сеть часто выбирала страховку. В длинных эпизодах к моменту ловушки право выбора уже истекло.',size=11.5)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#d9e3eb');ax.tick_params(length=0,pad=6);ax.set_axisbelow(True)
a.set_title('Доля платных заказов, %',loc='left',size=13,pad=14,weight='bold')
q=rows('profiles_means')[:3]
for k,(tag,key,clr) in enumerate([('Вечный отказ','lock',green),('Временный отказ','temporary',slate)]):
    arr=a.barh(np.arange(3)[::-1]+.17-.34*k,[float(r[key])*100 for r in q],height=.29,color=clr,label=tag)
    a.bar_label(arr,labels=[('%g'%round(float(r[key])*100,1)).replace('.',',') for r in q],padding=4,size=10)
a.set(xlim=(0,116),ylim=(-.55,2.95),yticks=[0,1,2],yticklabels=['Память','Просмотр','Прошлое'],xticks=[0,25,50,75,100],xlabel='Новые тестовые ситуации')
a.legend(frameon=False,loc='upper left',bbox_to_anchor=(-.05,1.03),ncol=2,fontsize=9.5,columnspacing=1.3)
data=sorted(rows('miss_paths'),key=lambda r:int(r['lock']))
y=np.arange(42)
start=[int(r['offer']) for r in data];end=[int(r['lock']) for r in data]
b.set_title('Все 42 пропуска исходной сети',loc='left',size=13,pad=14,weight='bold')
b.hlines(y,start,end,color='#d1dce4',lw=1.3)
b.scatter(start,y,color=green,label='Решение о проверке',s=16)
b.scatter(end,y,color=amber,label='Вход в ловушку',s=16)
b.set(xticks=[1,10,20,30,40,50,60],yticks=[],ylim=(-1.5,49),xlim=(0,66),xlabel='Номер решения в длинном эпизоде')
b.legend(loc='upper left',bbox_to_anchor=(-.05,1.03),frameon=False,ncol=2,fontsize=10)
fig.text(.045,.06,'Справа каждая линия — один эпизод без вмешательства. Начальная точка показывает, когда модуль получил бы единственное право выбора.',size=10)
fig.savefig('results/overview.png',dpi=150)
