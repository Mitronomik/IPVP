"""One row per line. Same synthetic purchase history, different payoffs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1]
df = pd.read_csv(root/'results/lines.csv').query("panel=='main16'").sort_values('full_d')
fig,axes = plt.subplots(1,2,figsize=(13,6.6),gridspec_kw={'width_ratios':[1.25,1]})
fig.subplots_adjust(left=.095,right=.96,top=.75,bottom=.18,wspace=.31)
ink,teal,honey,red = '#18314a','#087e80','#b56a08','#c13747'
fig.text(.025,.92,'№ 54   Что изменилось после пересмотра цели',fontsize=20,color=ink,weight='bold')
fig.text(.025,.855,'У каждой линии один и тот же опыт до покупки. Меняется только то, сколько проб использует рабочее решение.',fontsize=11.5,color=ink)
y = np.arange(len(df))
left,right = axes
left.set_title('Сколько проб пошло на решение внутри проверки',loc='left',fontsize=12,color=ink,pad=14)
left.hlines(y,df.short_d,df.full_d,color='#cad4db',lw=2)
left.scatter(df.short_d,y,s=54,color=honey,zorder=3)
left.scatter(df.full_d,y,s=60,color=teal,zorder=3)
common = df.full_shared>0
left.scatter(df.full_d[common],y[common],s=135,facecolor='none',edgecolor=red,linewidth=1.6,zorder=4)
left.set_xticks([1,4,8,12,16,20,24,28,32])
left.set_xlim(0,32.5)
left.set_yticks(y,df.seed)
right.set_title('Чистый прирост на новых задачах',loc='left',fontsize=12,color=ink,pad=14)
right.hlines(y,df.A_gain,df.full_gain,color='#cad4db',lw=2)
right.scatter(df.A_gain,y,color='#67758a',s=48,marker='s',zorder=3)
right.scatter(df.full_gain,y,color=teal,s=60,zorder=3)
right.set_yticks(y,[])
right.set_xticks([0,.01,.02,.03],['0','0,01','0,02','0,03'])
right.set_xlim(min(0,df.A_gain.min())-.001,max(.031,df.full_gain.max()+.002))
for ax in axes:
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#e4eaee')
    ax.tick_params(length=0,pad=6,colors=ink)
    ax.set_ylim(-.6,len(y)-.4)
def dot(label,color,marker='o',fill=True):
    return Line2D([],[],marker=marker,ms=8,linestyle='none',label=label,
                  markeredgecolor=color,markerfacecolor=color if fill else 'none')
fig.legend(handles=[dot('Одна проба в работе',honey),dot('Весь блок в работе',teal),
                    dot('Есть пересечение ролей',red,fill=False),dot('До пересмотра, № 53А','#67758a','s')],
           loc='lower center',ncols=4,frameon=False,bbox_to_anchor=(.5,.025),fontsize=11)
fig.savefig(root/'results/transfer.png',dpi=150)
