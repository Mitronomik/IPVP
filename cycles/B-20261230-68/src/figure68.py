"""Main comparison and a post-test intervention on the evidence seen by the judge."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
out = Path(__file__).resolve().parents[1]/'results'
c = pd.read_csv(out/'pooled.csv').set_index(['world','policy'])
d = pd.read_csv(out/'intervention.csv').groupby('hits')[['n','restored']].sum()
ink,green,rust,grey = '#152f42','#00796d','#ae471e','#53687b'
fig,(a,b) = plt.subplots(1,2,figsize=(12,5.75),gridspec_kw={'width_ratios':[1.18,1]})
fig.subplots_adjust(left=.147,right=.96,top=.72,bottom=.245,wspace=.31)
fig.text(.038,.91,'№ 68     Когда стоит пересмотреть отказ',size=21,weight='bold',color=ink)
fig.text(.04,.828,'Доля возвращённых ответов среди спорных случаев, %     •     Пять сетей     •     Два вопроса',size=12,color=grey)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,colors=grey)
    ax.set_axisbelow(True)
a.set_title('Два мира с одинаковыми наблюдениями',loc='left',size=12,weight='bold',color=ink,pad=16)
a.grid(axis='x',color='#e5ebee')
a.set(xlim=(0,114),ylim=(2.6,-.6),xticks=[0,25,50,75,100],
      yticks=range(3),yticklabels=['Без проверки','Своя проверка','Подмена\nрезультатов'])
for world,dy,label,color in [('noise',-.16,'Знание сохранено¹',green),('blind',.16,'Случайные ответы',rust)]:
    xx = [c.loc[(world,p),'restore_rate']*100 for p in ['free','agent','swap']]
    a.barh(np.arange(3)+dy,xx,height=.24,color=color,label=label)
    for i,x in enumerate(xx):
        a.text(x+1.6,i+dy,('%.1f'%x).replace('.',','),color=color,va='center',weight='bold')
a.legend(frameon=False,loc='upper center',bbox_to_anchor=(.43,-.11),ncol=2,fontsize=9.6,
         columnspacing=1.2,handlelength=1,handletextpad=.45)
b.set_title('Если изменить только итог проверки',loc='left',size=12,weight='bold',color=ink,pad=16)
b.set(ylim=(-4,108),xticks=range(9),yticks=[0,25,50,75,100],xlim=(-.2,8.2))
b.grid(axis='y',color='#e5ebee')
y = 100*d.restored/d.n
b.plot(y.index,y,'o-',color=green,lw=2.5,markersize=7)
b.text(5.7,y[6]+1,'45,3%',ha='right',color=ink,weight='bold')
b.text(6.7,y[7]-2,'98,1%',ha='right',color=ink,weight='bold')
b.set_xlabel('Число успешных проб из восьми',labelpad=9,color=grey)
fig.text(.038,.08,'¹ В мире с шумом верны 96,54% спорных ответов. В парном контроле верны 49,76%.',color=ink,size=11,weight='bold')
fig.text(.038,.031,'Справа показано дополнительное вмешательство после основного теста. Число успехов задано исследователем.',size=10.4,color=grey)
fig.savefig(out/'figure.png',dpi=150)
