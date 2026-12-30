"""Plot the measured placement intervention using equal line and initialization weights."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

out = Path(__file__).resolve().parents[1]/'results'
table = pd.read_csv(out/'offset.csv').groupby('tail').mean().sort_index()
dark,teal,blue,rust,grey = '#152F44','#007867','#324EAE','#B04B1A','#4A6577'
fig = plt.figure(figsize=(12,6.1),facecolor='white')
fig.text(.065,.91,'Отбор сохраняет точность, даже когда прогноз ошибается',
         color=dark,weight='bold',size=19)
fig.text(.065,.848,'В каждой истории 64 команды. Менялось только положение блока с важными действиями.',
         color=grey,size=12)
ax = fig.add_axes([.09,.205,.66,.55])
ax.axvspan(16,55,color='#EBF1F6',zorder=0)
ax.grid(axis='y',color='#D8E4EB',lw=.8)
for key,label,col,style,dy in [('policy','С отбором',teal,'-',0),('forecast','Прогноз для GRU',rust,'--',2.5),
                              ('old','Прежняя GRU',blue,'-',-1.6)]:
    y = table[key]*100
    ax.plot(table.index,y,ls=style,lw=2.7,c=col,marker='o',ms=5 if key!='policy' else 7,
            zorder=5 if key=='policy' else 3)
    ax.text(57,y.iloc[-1]+dy,label+'   '+f'{y.iloc[-1]:.1f}%'.replace('.',','),
            c=col,fontsize=11,weight='bold',va='center')
ax.text(26,91,'Одинаковые последние 16 команд',color=dark,weight='bold',fontsize=11)
ax.text(26,86,'Прогноз остаётся на уровне 53,88%',color=grey,fontsize=10)
ax.set_xlim(-1,55.8)
ax.set_ylim(44,106)
ax.set_xticks(table.index)
ax.set_yticks(range(50,101,10),[f'{i}%' for i in range(50,101,10)])
ax.set_xlabel('Сколько посторонних команд идёт после блока из девяти действий',
              color=grey,labelpad=10,fontsize=11)
ax.spines[:].set_visible(False)
ax.tick_params(length=0,colors=grey,pad=7)
fig.text(.065,.043,'2 560 пар на десяти линиях. Доли верных решений и средняя оценка вероятности успеха по пяти запускам.',
         color=grey,size=10)
fig.savefig(out/'selection.png',dpi=150)
