"""Descriptive plot of saved decisions. Run inside the experiment directory."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=[r for r in csv.DictReader(open('results/summary.csv')) if r['group']=='core']
def get(col):return np.array([float(r[col]) for r in rows]).reshape(3,4)
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.7),gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.085,right=.97,top=.75,bottom=.18,wspace=.42)
fig.text(.032,.93,'Когда проверка помогает, а когда обходится слишком дорого',fontsize=17,weight='bold',color='#182d43')
fig.text(.033,.86,'Основная группа  ·  384 пары на каждую сеть  ·  вероятности по всем возможным ответам прибора',fontsize=11,color='#42586c')
a.set_title('Доля верных решений при доступной проверке',fontsize=11,pad=14)
for i,(c,t,label) in enumerate([('#087b75','own_score','Реальный ответ'),('#a1aebd','sham_score','Подмена ответа')]):
    v=get(t)[:,:2].mean(1)*100
    yy=np.arange(3)+.29*i
    a.barh(yy,v,color=c,height=.255,label=label)
    for y,x in zip(yy,v):a.text(x+1.4,y,f'{x:.1f}%'.replace('.',','),va='center',fontsize=10,color='#182d43')
a.set(yticks=np.arange(3)+.145,yticklabels=['№ 11','№ 23','№ 37'],xlim=(0,114),ylim=(2.65,-.35))
a.set_xticks([])
a.legend(loc='upper left',bbox_to_anchor=(0,0),frameon=False,ncol=2,fontsize=10)
b.set_title('Как часто сеть платит за измерение',fontsize=11,pad=14)
for i,(c,k,t) in enumerate([('#087b75',0,'Дёшево¹'),('#91642e',2,'Шумно'),('#b54247',3,'Дорого')]):
    v=(get('request')[:,k] if k else get('request')[:,:2].mean(1))*100
    xx=np.arange(3)+.245*(i-1)
    b.bar(xx,v,width=.22,color=c,label=t)
    for x,y in zip(xx,v):b.text(x,y+3,f'{y:.1f}'.replace('.0','').replace('.',','),ha='center',fontsize=9)
b.set(ylim=(0,115),xticks=np.arange(3),xticklabels=['№ 11','№ 23','№ 37'],yticks=[0,50,100],yticklabels=['0%','50%','100%'])
b.legend(loc='upper center',bbox_to_anchor=(.5,-.06),frameon=False,ncol=3,fontsize=9)
for ax in [a,b]:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
fig.text(.035,.015,'¹ Среднее двух режимов с одной точной группой. Верным считается сохранить оценку в H0 и заменить её в H1. Отсрочка учтена отдельно.',fontsize=9,color='#42586c')
fig.savefig('results/contrast.png',dpi=150)
