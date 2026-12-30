"""Descriptive consolidation only. Single mean across seeds for equal sized rows."""
import csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
src=list(csv.DictReader(open('results/summary.csv')))
names=['pool','same','shuffle','varied','strata']
labels=['Старое сравнение','Прежние условия','Перемешаны классы','Разные условия','Явное выравнивание']
out=[]
for g in ['biased','clean','under','over','no_shift','no_link','neither','biased_world0','biased_world1','biased_world2']:
    for name in names:
        rows=[r for r in src if r['group']==g and r['method']==name]
        assert len(rows)==3 and len(set(r['n'] for r in rows))==1
        z=dict(group=g,method=name)
        for k in ('n','wrong_sign','closer','worse'):z[k]=sum(int(r[k]) for r in rows)
        for k in ['mae','regret','moved','directed','moved_weight','estimate','true_G']:
            z[k]=np.mean([float(r[k]) for r in rows])
        out.append(z)
with open('results/combined.csv','x') as file:
    w=csv.DictWriter(file,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
for key in ('mae','regret'):
    print(key,'reduction',1-out[3][key]/out[0][key],'vs explicit ratio',out[3][key]/out[4][key])
print('matplotlib',matplotlib.__version__)
ink='#18364d'
colors=['#667d92','#a9bacc','#a9bacc','#057e70','#be5a25']
fig,axes=plt.subplots(1,2,figsize=(12,5.25))
fig.subplots_adjust(left=.22,right=.955,bottom=.2,top=.72,wspace=.25)
fig.text(.032,.895,'Когда пересмотр самооценки помогает, а когда мешает',color=ink,weight='bold',size=18)
fig.text(.032,.81,'Средняя абсолютная ошибка оценки выгоды. Меньше — лучше. Масштаб двух панелей различается.',color=ink,size=11.5)
for ax,t,g,mx in zip(axes,['Есть смещение · 1 152 задачи','Смещения нет · 1 440 задач'],['biased','clean'],[.25,.0125]):
    v=[r['mae'] for r in out if r['group']==g]
    ax.set_title(t,fontsize=12,fontweight='bold',color=ink,pad=10)
    ax.barh(range(5),v,color=colors,height=.58)
    ax.set(xlim=(0,mx),ylim=(4.6,-.6),xticks=[],yticks=range(5),yticklabels=labels if g=='biased' else ['']*5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=9,labelsize=11,colors=ink)
    for i,x in enumerate(v):ax.text(x+mx*.015,i,('%.4f'%x).replace('.',','),va='center',color=ink,fontweight='bold')
fig.text(.032,.095,'При обучении зелёной модели менялась зависимость цены от класса задачи. На экзамене модель фиксирована.',size=10.5,color=ink)
fig.text(.032,.043,'Оранжевый ориентир — заданное исследователем сравнение методов при одинаковом составе задач.',size=10.5,color=ink)
fig.savefig('results/contrast.png',dpi=140)
