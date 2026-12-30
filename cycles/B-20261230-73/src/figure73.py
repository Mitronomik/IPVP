"""Generate the B73 comparison from the corrected summaries."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
out = Path(__file__).resolve().parents[1]/'results'
p = pd.read_csv(out/'pooled.csv').query("cohort=='stalled' and horizon==8").set_index(['scene','policy'])
dark,teal,gray,orange = '#122F46','#007369','#536D83','#AE471F'
plt.rcParams.update({'text.color':dark,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':dark,
                     'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False})
fig = plt.figure(figsize=(13.6,6))
fig.text(.038,.90,'Две задачи на последнем шаге',weight='bold',size=22)
fig.text(.039,.827,'№ 73    /    7 680 пар эпизодов    /    8 раундов    /    Сети 661, 663, 664    /    В каждой паре первые семь раундов совпадают',size=12,color=gray)
policies = ['old','agent','raw','shuffle']
labels = ['№ 72','№ 73','Порог по сводке','Перемешанные цели']
for j,(metric,title) in enumerate([('none','Лишняя покупка'),('final','Изменение с пробой'),('both','Обе задачи решены')]):
    ax = fig.add_axes([.202+j*.266,.251,.223,.43])
    ax.set_title(title,loc='left',size=13,weight='bold',pad=30)
    ax.text(0,1.04,['без полезной связи','при появлении связи в конце','в одной паре эпизодов'][j],transform=ax.transAxes,color=gray,fontsize=10)
    for i,policy in enumerate(policies):
        col = teal if i==1 else gray
        val = 100*p.loc[('none' if j==0 else 'final',policy),['avg_reviews','avg_success','avg_paired'][j]]
        ax.barh(3-i,val,color=col,height=.43)
        ax.text(val+2,3-i,f'{val:.2f}%'.replace('.',','),va='center',color=col,weight='bold',size=11)
        if j==0:
            ax.text(-4,3-i,labels[i],ha='right',va='center',color=dark if i!=1 else teal,
                    weight='bold' if i==1 else 'normal',size=12)
    ax.axvline(0,color='#98ABBB',lw=.8)
    ax.set(xlim=(0,120),ylim=(-.5,3.5),xticks=[],yticks=[])
fig.text(.039,.155,'В первой колонке лучше меньшая доля, в остальных — большая.',color=gray,size=11)
fig.text(.039,.066,'№ 73 решил обе задачи в 6 177 парах. Простой порог по сводке дал почти тот же результат — 6 172 пары.',weight='bold',color=teal,size=13)
fig.savefig(out/'figure.png',dpi=150)
