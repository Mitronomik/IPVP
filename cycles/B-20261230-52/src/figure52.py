"""Reproduce the two main comparisons from the archived test tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root/'results'
df = pd.read_csv(out/'outcomes.csv.gz').query("panel=='main16' and group=='known'")
hist = df.groupby(['policy','n']).gain.mean().unstack(0)
a = pd.read_csv(root/'A/results/lines.csv').query("panel=='main16' and group=='novel'")
p = a.groupby('price').mean(numeric_only=True)
navy,green,orange,grey = '#17364c','#00796a','#bd482e','#536877'
plt.rcParams.update({'text.color':navy,'xtick.color':grey,'ytick.color':grey,'font.size':11,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#c3d0d5','axes.titleweight':'bold','axes.titlecolor':navy})
fig,(ax,bx) = plt.subplots(1,2,figsize=(12,6.35))
fig.subplots_adjust(left=.075,bottom=.235,right=.97,top=.715,wspace=.26)
fig.text(.035,.914,'№ 52    Когда можно сэкономить на проверках?',fontsize=19,weight='bold')
fig.text(.035,.843,'Чистый выигрыш к решению без новых проб, в условных единицах за эпизод. Среднее по 13 линиям.',fontsize=11.6,color=grey)
ax.set_title('Прежняя цена за блок 0,016',loc='left',pad=11)
pos = np.arange(len(hist))
for tag,c,k,name in [('parent',orange,-.18,'№ 51'),('learned',green,.18,'№ 52')]:
    ax.bar(pos+k,hist[tag],width=.36,color=c,label=name)
ax.set_xticks(pos,hist.index)
ax.set_yticks([-.02,0,.02,.04,.06,.08,.10,.12])
ax.set_ylim(-.03,.13)
ax.set_xlabel('Число уже известных исходов',labelpad=9,color=navy)
ax.legend(frameon=False,loc='upper right',ncol=2)
bx.set_title('Новые размеры журналов',loc='left',pad=11)
pos = np.arange(3)
for tag,c,k,name in [('parent',orange,-.25,'№ 51'),('full',green,0,'№ 52'),('learned',navy,.25,'№ 52А')]:
    bx.bar(pos+k,p[tag],width=.24,color=c,label=name)
bx.set_xticks(pos,['0,008','0,016','0,032'])
bx.set_xlabel('Цена блока из 32 проб',labelpad=9,color=navy)
bx.set_ylim(-.03,.047)
bx.set_yticks([-.02,-.01,0,.01,.02,.03,.04])
bx.legend(frameon=False,loc='upper right',ncol=3,fontsize=10,columnspacing=1.2)
for axis in (ax,bx):
    axis.axhline(0,color=grey,lw=.9)
    axis.set_axisbelow(True)
    axis.tick_params(length=0,pad=6)
    axis.grid(axis='y',color='#e0e9ed')
    axis.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
fig.text(.04,.057,'При 24, 32 и 48 известных исходах старая стратегия\nтеряла ресурсы. Отмена части покупок вернула выигрыш.',color=grey,fontsize=10.4)
fig.text(.546,.057,'В № 52А сеть оценивает пользу проверки только\nпо данным из уже купленных блоков.',color=grey,fontsize=10.4)
fig.savefig(out/'spending.png',dpi=165)
