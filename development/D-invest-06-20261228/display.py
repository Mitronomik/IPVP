"""Plot sensitivity using saved pair summaries only."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
rows=list(csv.DictReader(open('results/sensitivity.csv')))
def value(r,m,k):return sum(float(x[k]) for x in rows if x['risk']==r and x['method']==m and x['mistakes']=='one')/3
fig,axes=plt.subplots(1,2,figsize=(11,4.35))
fig.subplots_adjust(left=.13,right=.95,top=.72,bottom=.22,wspace=.50)
fig.text(.032,.907,'Когда сеть упускает выгодную проверку',weight='bold',size=18,color='#162e42')
fig.text(.032,.825,'Ошибка только в одном правиле из двух  ·  цена проверки 0,025  ·  выигрыш от смены ошибочного правила 0,17',size=11,color='#415469')
for ax,r,title in zip(axes,['HH','LL'],['Исходная вероятность потери 50%','Исходная вероятность потери 20%']):
    ax.set_title(title,fontsize=11,pad=12,weight='bold',color='#162e42')
    for j,(m,c) in enumerate([('own','#04776a'),('balance','#336199'),('simple','#8b98a7')]):
        v=value(r,m,'pair_correct')*100
        ax.barh(j,v,height=.48,color=c)
        ax.text(v+2,j,f'{v:.1f}%'.replace('.',','),va='center',color=c,weight='bold',fontsize=11)
    ax.set(yticks=[0,1,2],yticklabels=['Сама сеть','Обязательная\nпроверка','Простое правило'],xlim=(0,119),ylim=(2.5,-.5),xticks=[0,50,100],xticklabels=['0%','50%','100%'])
    ax.tick_params(length=0,pad=6)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis='x',color='#dee6ed')
fig.text(.033,.06,'Доля пар, где исправлено только ошибочное правило. Среднее трёх контроллеров, по 1 088 пар на условие.',fontsize=10,color='#415469')
fig.savefig('results/contrast.png',dpi=150)
