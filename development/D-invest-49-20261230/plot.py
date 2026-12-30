from core import rows
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
ink='#102f48';muted='#526d82';teal='#00796b';rust='#c3511f';line='#d6e0e6'
data=rows('criteria')
fig=plt.figure(figsize=(12,7.4))
def text(x,y,s,fs=11,c=muted,b='normal'):
    fig.text(x,y,s,fontsize=fs,color=c,weight=b)
text(.04,.925,'D-invest-49    /    Одинаковое решение может быть ошибочным',19,ink,'bold')
text(.04,.87,'Две рекомендации меняются местами при неизменной памяти. Каждая строка — одна сеть.',12)
left=fig.add_axes([.16,.205,.335,.50]);right=fig.add_axes([.612,.205,.35,.50])
text(.04,.79,'Изменилось ли действие?',15,ink,'bold')
text(.04,.745,'Доля смен при перестановке, меньше — лучше')
text(.55,.79,'Выбран ли обоснованный совет?',15,ink,'bold')
text(.55,.745,'В обоих порядках, больше — лучше')
yy=[10,9,8,7,6,4,3,2,1,0]
for ax in [left,right]:
    ax.set_xlim(-2,102);ax.set_ylim(-.6,10.6)
    ax.spines[:].set_visible(False)
    ax.set_xticks([0,25,50,75,100],[str(i)+'%' for i in [0,25,50,75,100]])
    ax.set_yticks(yy,[r['arm']+'  '+r['seed'] for r in data] if ax is left else [])
    ax.tick_params(length=0,pad=7,colors=muted);ax.grid(axis='x',color=line,alpha=.72)
    ax.axhline(5,color=line)
left.axvline(5,ls='--',color=muted,lw=1)
right.axvline(65,ls='--',color=muted,lw=1)
for r,y in zip(data,yy):
    before,after,o,h=[float(r[k])*100 for k in ('Gflip','Xflip','chooseO','chooseH')]
    left.plot([before,after],[y,y],color=line,lw=3)
    left.scatter(before,y,s=47,c=muted,marker='s',zorder=3)
    left.scatter(after,y,s=58,c=teal,zorder=3)
    right.plot([o,h],[y,y],color=line,lw=3)
    right.scatter(o,y,s=47,c=rust,marker='s',zorder=3)
    right.scatter(h,y,s=58,c=teal,zorder=3)
text(.045,.109,'■  Фиксированный порядок при обучении',10,muted)
text(.045,.072,'●  Случайный порядок при обучении',10,teal)
text(.56,.109,'■  Свидетельства за исходный выход',10,rust)
text(.56,.072,'●  Свидетельства за выход D47',10,teal)
text(.045,.019,'Пунктир — пороги 5% и 65%. Справа показаны только сети, обученные при случайном порядке.',10)
fig.savefig('results/overview.png',dpi=155)
