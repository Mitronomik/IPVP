"""Show every length, including defects introduced only after repair."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
df = pd.read_csv(root/'results/history.csv')
tests = pd.read_csv(root/'results/trials.csv').query("arm=='self'").set_index('seed')
seeds = tests.index.tolist()
sizes = np.arange(8,65)
grey,red,gold,ink = '#dce8ed','#cd4840','#eca626','#163349'
fig,axes = plt.subplots(2,1,figsize=(14,7.8))
fig.subplots_adjust(left=.10,right=.974,top=.785,bottom=.158,hspace=.46)
fig.text(.032,.93,'№ 56   Где проверка давала сбой',fontsize=21,weight='bold',color=ink)
fig.text(.032,.877,'Каждая строка представляет одну из восьми затронутых сетей. Столбцы показывают число проб в блоке.',fontsize=12,color=ink)
for ax,key,title in zip(axes,('b55a','b56'),('До исправления     ·     84 сбоя','После исправления     ·     4 новых сбоя')):
    p = df.pivot(index='seed',columns='m',values=key).loc[seeds,sizes]
    matrix = p.apply(lambda x:x.map({'ok':0,'shared':1,'empty':2})).to_numpy()
    ax.imshow(matrix,cmap=ListedColormap([grey,red,gold]),vmin=0,vmax=2,aspect='auto',interpolation='nearest')
    ax.set_yticks(range(len(seeds)),seeds)
    ticks = [8,12,16,20,24,28,32,36,40,44,48,52,56,60,64]
    ax.set_xticks(np.array(ticks)-8,ticks)
    ax.set_title(title,loc='left',color=ink,pad=10,fontsize=13,weight='bold')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,colors=ink,labelsize=10)
    for i in range(len(seeds)-1):
        ax.axhline(i+.5,color='white',lw=1.6)
    for i in range(len(sizes)-1):
        ax.axvline(i+.5,color='white',lw=.72)
    if key=='b55a':
        ax.scatter(tests.m-8,range(len(seeds)),color=ink,edgecolor='white',s=62,zorder=3)
    else:
        for i,j in zip(*np.where(matrix!=0)):
            ax.text(j,i,str(j+8),ha='center',va='center',color='white',fontsize=9,weight='bold')
fig.legend(handles=[Patch(color=c,label=t) for c,t in [(grey,'Роли разделены'),(gold,'Проверка пуста'),(red,'Пробы пересекаются')]]+
           [Line2D([],[],marker='o',ms=8,linestyle='none',color=ink,label='Выбранное испытание')],
           loc='lower center',bbox_to_anchor=(.5,.025),ncols=4,frameon=False,fontsize=11)
fig.savefig(root/'results/coverage.png',dpi=150)
