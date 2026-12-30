"""Initial value of information and paired utility on new decisions."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
out = Path(__file__).resolve().parents[1]/'results'
runs = [661,663,664]
s = pd.read_csv(out/'selection.csv').query("history=='real'").set_index(['run','model'])
u = pd.read_csv(out/'pooled.csv').query("cohort=='stalled' and condition=='natural'").set_index('policy')
yoked = pd.read_csv(out/'yoked.csv').query('run in [661,663,664]').unrelated.mean()
ink,green,rust,grey = '#143549','#00796d','#ae471e','#53687b'
fig,(a,b) = plt.subplots(1,2,figsize=(12,5.75))
fig.subplots_adjust(left=.085,right=.946,top=.713,bottom=.233,wspace=.61)
fig.text(.038,.91,'№ 70    Три сети вернулись к исследованию',size=21,weight='bold',color=ink)
fig.text(.04,.828,'Пересмотр уже оплаченных наблюдений   •   7 680 новых эпизодов   •   Лимит восемь проверок на эпизод',size=12,color=grey)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,colors=grey)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e5ebee')
    ax.axvline(0,color=ink,lw=1)
a.set_title('Оценка выгоды первой проверки',loc='left',size=12,weight='bold',color=ink,pad=16)
a.set(xlim=(-.55,3.55),ylim=(2.6,-.6),xticks=[0,1,2,3],yticks=range(3),yticklabels=runs)
for j,k in enumerate(runs):
    for off,key,color,label in [(-.16,'first_slow',green,'Медленные изменения'),(.16,'first_fast',ink,'Быстрые')]:
        v = s.loc[(k,'rprop'),key]
        a.barh(j+off,v,height=.23,color=color,label=label if j==0 else None)
        a.text(v+.06,j+off,('%.2f'%v).replace('.',','),color=color,va='center',weight='bold')
    a.scatter([s.loc[(k,'old'),'first_slow']],[j],color=rust,s=45,zorder=3)
a.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.102),ncol=2,fontsize=9.4,handlelength=1, columnspacing=1.2)
b.set_title('Полезность за решение после затрат',loc='left',size=12,weight='bold',color=ink,pad=16)
labels=['Свой график','По расписанию','Восемь сразу','Без пересмотра','Чужие пробы¹']
values=[u.loc[k,'utility'] for k in ('agent','periodic','front','old')]+[yoked]
b.set(xlim=(-.075,.325),ylim=(4.65,-.65),xticks=[0,.1,.2,.3],xticklabels=['0','0,1','0,2','0,3'],yticks=range(5),yticklabels=labels)
for i,v in enumerate(values):
    color = green if not i else (rust if i==4 else grey)
    b.barh(i,v,height=.47,color=color)
    b.text(max(0,v)+.008,i,('%.3f'%v).replace('.',','),color=color,va='center',weight='bold')
fig.text(.038,.079,'До пересмотра все три сети оценивали первую проверку в −0,25 (оранжевые точки).',size=11.4,color=ink,weight='bold')
fig.text(.038,.031,'¹ Результаты проб из других эпизодов того же контекста. Общее число проверок и выданных ответов сохранено.',size=10.4,color=grey)
fig.savefig(out/'figure.png',dpi=150)
