from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

out = Path(__file__).resolve().parents[1]/'results'
m = pd.read_csv(out/'metrics.csv')
s = m[(m.arm=='agent')&(m.line==0)&(m.law=='all')&(m.run!=0)]
c = m[(m.run==0)].set_index('arm')
ink,blue,rust,grey = '#142f43','#08766f','#ac451c','#546776'
fig,axs = plt.subplots(1,3,figsize=(11.5,4.6))
fig.subplots_adjust(top=.69,bottom=.24,left=.065,right=.97,wspace=.31)
fig.text(.03,.89,'№ 66    Восстановление надёжнее, чем отказ от догадки',size=19,weight='bold',color=ink)
fig.text(.03,.802,'Доля решений по пяти сетям, %     •     Оба вопроса вместе     •     Штриховая линия показывает порог протокола',size=11,color=grey)
for j,(key,title,cut) in enumerate([('recover','Верный ответ при\nдоступной копии',90),
             ('lost_stop','Отказ при полной\nутрате знания',95),
             ('lost_skip','Пропуск бесполезного\nзапроса при утрате',90)]):
    ax = axs[j]
    ax.set_title(title,fontsize=12,weight='bold',loc='left',pad=8,color=ink)
    ax.set_xlim(65,105)
    ax.set_ylim(4.55,-.55)
    ax.set_yticks(range(5),s.run.astype(str))
    ax.set_xticks([70,80,90,100])
    ax.axvline(cut,ls='--',lw=1,color=grey)
    ax.tick_params(length=0,colors=grey,pad=5)
    ax.spines[:].set_visible(False)
    for i,x in enumerate(100*s[key]):
        color = blue if x>=cut else rust
        ax.plot([65,100],[i,i],color='#e0e9ed',lw=2,zorder=0)
        ax.scatter(x,i,color=color,s=53)
        ax.text(x-1.6,i,('%.1f'%x).replace('.',','),ha='right',va='center',color=color,fontsize=10,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.3))
fig.text(.03,.085,'Только сеть 663 прошла все критерии на каждом вопросе отдельно.',size=12,color=ink,weight='bold')
fig.text(.03,.033,'При внезапной утрате после безошибочной серии все сети отвечали. Половина ответов оказалась неверной.',size=10.6,color=grey)
fig.savefig(out/'figure.png',dpi=150)
