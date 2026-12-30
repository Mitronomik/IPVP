"""Russian plot from the archived timing and control tables."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
out = Path(__file__).resolve().parents[1]/'results'
p = pd.read_csv(out/'purchases.csv').query("cohort=='stalled'").set_index(['scene','policy'])
dark,teal,red,gray = '#132F49','#08776D','#B24927','#526C83'
plt.rcParams.update({'text.color':dark,'axes.labelcolor':gray,'xtick.color':gray,
                     'ytick.color':gray,'font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,(a,b) = plt.subplots(1,2,figsize=(13.6,5.9))
fig.subplots_adjust(left=.055,right=.97,top=.715,bottom=.245,wspace=.17)
fig.text(.04,.90,'Сеть научилась ждать, но часто зря тратила пересмотр',weight='bold',size=21)
fig.text(.04,.827,'№ 72    /    Сети 661, 663 и 664    /    По 7 680 эпизодов    /    Доля всех эпизодов с пересмотром в данном раунде',size=12,color=gray)
x = np.arange(1,9)
for ax,s,title in [(a,'late','Связь появляется в пятом раунде'),(b,'none','Связь так и не появилась')]:
    ax.set_title(title,loc='left',pad=17,weight='bold',size=14)
    ymax = 100 if s=='late' else 45
    ax.set(ylim=(0,ymax),xticks=x,xlim=(.5,8.5),yticks=[],xlabel='Раунд')
    ax.tick_params(length=0,pad=6)
    ax.axhline(0,color='#9CAAB5',lw=1)
    for name,color,shift,label in [('prior',gray,-.19,'Контроллер № 71'),('agent',teal,.19,'Контроллер № 72')]:
        row = p.loc[(s,name)]
        y = 100*row.loc['round_1':'round_8'].values/row.episodes
        ax.bar(x+shift,y,width=.35,color=color,label=label)
        for t,h in zip(x,y):
            if h>=ymax*.119 and not (s=='late' and t==5 and name=='prior'):
                ax.text(t+shift,h+ymax*.025,f'{h:.1f}'.replace('.',',')+'%',ha='center',color=color,size=10,weight='bold')
a.axvline(4.5,ls='--',color=gray,lw=1)
a.text(4.25,85,'До смены условий',ha='right',size=11,color=gray)
a.text(4.25,74,'85,68% → 4,17%',ha='right',size=15,color=teal,weight='bold')
b.text(4.5,42,'73,54% ложных запусков № 72',ha='center',size=11,weight='bold',color=red)
b.text(4.5,38,'пришлись на раунды 7 и 8',ha='center',color=red,size=11)
fig.legend(*a.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.075),frameon=False,ncol=2)
fig.text(.5,.034,'При поздней смене сеть выбрала раунды 5–6 в 95,72% эпизодов. Без смены условий отказалась от пересмотра только в 11,02%.',ha='center',fontsize=11)
fig.savefig(out/'figure.png',dpi=150)
