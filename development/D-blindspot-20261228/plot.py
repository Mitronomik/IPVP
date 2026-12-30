"""Visualization for the preplanned paired experiments."""
import csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
rows=list(csv.DictReader(open('results/cycles.csv')))
fig,axs=plt.subplots(2,2,figsize=(12,7.8))
fig.subplots_adjust(left=.077,right=.965,top=.795,bottom=.115,wspace=.19,hspace=.46)
navy='#183348'
colors=['#00786C','#AC521B','#5A56AC']
fig.text(.039,.94,'Как меняется способ получения данных',fontsize=20,color=navy,weight='bold')
fig.text(.039,.89,'Доля решений в затронутой группе по циклам, %   ·   2 048 общих эпизодов в каждом условии',fontsize=12,color=navy)
x=np.arange(1,41)
for ax,(k,title) in zip(axs.ravel(),[('B','Когда полезен B • выбор B'),('C','Когда полезен C • выбор C'),
                                  ('reverse','После замены • выбор нового метода'),('restore','После восстановления • возврат к A')]):
    ax.axvspan(8.5,12.5,color='#E7EEF1')
    if k in ('reverse','restore'):ax.axvline(24.5,c=navy,ls=':',lw=1.6)
    for s,col in zip(('11','23','37'),colors):
        def series(key,prop):
            return np.array([float(r[prop] or 'nan') for r in rows if r['world']==key and r['policy']==s])
        if k=='reverse':
            with np.load('raw/exam.npz') as d, np.load(f'raw/run_{s}_reverse.npz') as z:
                m=(d['order']==d['damaged'])
                y=((z['choice']==(3-d['good']))&m).reshape(40,3,-1).sum(1).mean(1)
        else:y=series(k,'A' if k=='restore' else k)
        ax.plot(x,100*y,color=col,lw=2)
    ax.set(title=title,xlim=(1,40),ylim=(-2,102),xticks=[1,8,16,24,32,40],yticks=[0,25,50,75,100])
    ax.title.set_color(navy)
    ax.title.set_fontweight('bold')
    ax.set_title(title,pad=9)
    ax.tick_params(length=0,colors=navy,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DDE4E7')
    for sp in ax.spines.values():sp.set_visible(False)
fig.legend(handles=[Line2D([],[],color=c,lw=2.5,label=s) for c,s in zip(colors,['Сеть 11','Сеть 23','Сеть 37'])],
           frameon=False,loc='lower left',bbox_to_anchor=(.026,.007),ncol=3,fontsize=10)
fig.text(.40,.031,'Полоса – начало сбоя в циклах 9–13. Пунктир – вторая смена с цикла 25.',size=10,color=navy)
fig.savefig('results/behavior.png',dpi=145)
print(matplotlib.__version__)
