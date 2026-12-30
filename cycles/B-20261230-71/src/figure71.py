"""Generate the Russian figure from the frozen summaries."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
out = Path(__file__).resolve().parents[1]/'results'
p = pd.read_csv(out/'pooled.csv').query("cohort=='stalled'")
u = p.pivot(index='scene',columns='policy',values='utility')
d = pd.read_csv(out/'timing.csv').query("run in (661,663,664)")
x = d[d.scene=='late'].groupby('round').sum(numeric_only=True)
shares = x.buys/x.episodes*100
dark,teal,red,gray = '#142B44','#08786E','#BE4826','#586D82'
plt.rcParams.update({'text.color':dark,'axes.labelcolor':gray,'xtick.color':gray,
                     'ytick.color':dark,'font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,(a,b) = plt.subplots(1,2,figsize=(13.6,5.6),gridspec_kw={'width_ratios':[1.08,1]})
fig.subplots_adjust(left=.055,right=.968,top=.70,bottom=.22,wspace=.50)
fig.text(.04,.90,'Единственный пересмотр чаще запускался слишком рано',weight='bold',size=21)
fig.text(.04,.826,'№ 71    /    Сети 661, 663 и 664    /    7 680 эпизодов на сценарий    /    Лимит 8 единиц, пересмотр стоит 2',color=gray,size=12)
a.set_title('Когда купили пересмотр при поздней смене',loc='left',pad=14,weight='bold',size=13)
a.bar(x.index,shares,color=[red]*4+[teal]*4,width=.72)
a.axvline(4.5,ls='--',color=gray,lw=1)
a.text(4.71,40,'Связь появилась',color=teal,weight='bold')
for i,v in shares.items():
    a.text(i,v+1.1,(f'{v:.1f}%' if v else '0').replace('.',','),ha='center',size=10)
a.set(ylim=(0,46),xticks=x.index,yticks=[],xlabel='Раунд',xlim=(.45,8.55))
a.tick_params(length=0,pad=6)
b.set_title('Полезность за решение',loc='left',pad=14,weight='bold',size=13)
labels = ['Связь с начала','С 5-го раунда','Без связи','Равная смесь']
idx = ['early','late','none']
for col,y,c,name in [('agent',.12,teal,'Выбор сети'),('fifth',-.12,gray,'Всегда в 5-м')]:
    v = u.loc[idx,col].tolist()
    v.append(np.mean(v))
    positions = np.arange(3,-1,-1)+y
    b.barh(positions,v,color=c,height=.19,label=name)
    for row,h in zip(positions,v):
        b.text(max(0,h)+.005,row,f'{h:+.4f}'.replace('.',','),va='center',color=c,size=10)
b.axvline(0,color=dark,lw=.6)
b.set(xticks=[],yticks=[3,2,1,0],yticklabels=labels,xlim=(-.008,.30))
b.tick_params(length=0,pad=6)
b.legend(loc='upper left',bbox_to_anchor=(0,-.045),frameon=False,ncol=2,fontsize=10)
fig.text(.04,.053,'До смены условий пересмотр потратили в 85,85% эпизодов. На раунды 5–6 осталось 14,15% при требовании не менее 70%.',size=11,color=red,weight='bold')
fig.savefig(out/'figure.png',dpi=150)
