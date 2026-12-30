"""One row per line with a regression at any monitored size."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
folder = root/'A/results'
lines = pd.read_csv(folder/'lines.csv').query("group!='intact'").sort_values('multi_delta')
roles = pd.read_csv(folder/'roles.csv').query("group!='intact'")
roles['code'] = np.where(roles.v*roles.d==0,2,(roles.shared>0).astype(int))
teal,red,gold,ink = '#117876','#c74941','#f2b045','#19324b'
fig,axes = plt.subplots(1,4,figsize=(14,6.6),
        gridspec_kw={'width_ratios':[1,1,1.9,2.1]})
fig.subplots_adjust(left=.085,right=.97,top=.72,bottom=.22,wspace=.22)
fig.text(.025,.92,'№ 55А   Где восстановилась независимость проверки',fontsize=20,color=ink,weight='bold')
fig.text(.025,.85,'Каждая строка соответствует одной сети. Над столбцами указано число проб в блоке.',fontsize=12,color=ink)
for i,(tag,title) in enumerate([('current','После № 54'),('final','После № 55'),('multi','После № 55А')]):
    ax = axes[i]
    sizes = [16,24,32] if i<2 else [12,16,20,24,28,32,40,64]
    matrix = roles[roles.method==tag].pivot(index='seed',columns='m',values='code').loc[lines.seed,sizes]
    ax.imshow(matrix,cmap=ListedColormap([teal,red,gold]),vmin=0,vmax=2,aspect='auto',interpolation='nearest')
    ax.set_xticks(range(len(sizes)),sizes)
    ax.xaxis.tick_top()
    for t in ax.get_xticklabels():
        if int(t.get_text()) in [16,24,32]:
            t.set_fontweight('bold')
    for y in range(len(lines)-1):
        ax.axhline(y+.5,lw=2,color='white')
    for x in range(len(sizes)-1):
        ax.axvline(x+.5,lw=2,color='white')
    ax.set_title(title,pad=14,weight='bold',color=ink,fontsize=13)
    ax.set_yticks(range(len(lines)),lines.seed if not i else [])
ax = axes[-1]
ax.set_title('Прирост к № 54 на новом тесте',fontsize=12,weight='bold',color=ink,pad=14)
delta = lines.multi_delta.values*1000
ax.barh(range(len(lines)),delta,color=[teal if v>=0 else red for v in delta],height=.62)
ax.axvline(0,color=ink,lw=1)
ax.xaxis.tick_top()
ax.set_xticks([-.1,0,.1,.2,.3,.4])
ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:format(v,'.1f').replace('.',',')))
ax.set_xlim(-.13,.48)
ax.set_yticks([])
for ax in axes:
    ax.set_ylim(len(lines)-.5,-.5)
    ax.tick_params(pad=5,length=0,labelsize=10,colors=ink)
    ax.spines[:].set_visible(False)
fig.legend(handles=[Patch(color=c,label=t) for c,t in [(teal,'Роли разделены'),(red,'Есть пересечение'),
             (gold,'Нет проверочных проб')]],loc='lower left',bbox_to_anchor=(.075,.102),
           ncols=3,frameon=False,fontsize=11)
fig.text(.083,.055,'При отборе в № 55А проверяли 16, 24 и 32 пробы. Остальные длины использовали только для оценки переноса.',color=ink,fontsize=10.5)
fig.text(.715,.14,'Разница выплат на 1000 эпизодов',color=ink,fontsize=10)
fig.savefig(root/'results/recovery.png',dpi=150)
