"""Descriptive comparison only. Inputs are saved summary rows."""
import csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
with open('results/summary.csv') as f:
    data={(r['seed'],r['policy'],r['world']):r for r in csv.DictReader(f)}
fig,ax=plt.subplots(figsize=(11,5.25))
fig.subplots_adjust(left=.34,right=.94,bottom=.2,top=.72)
navy='#183348'
teal='#00786C'
orange='#B04A16'
fig.text(.04,.906,'Когда агент сам выбирает проверку',weight='bold',size=20,color=navy)
fig.text(.04,.835,'Доля задач с указанным решением или прогнозом, по 4 096 задач каждого типа',size=12,color=navy)
labels=[]
for y,(k,stat,caption) in enumerate([
    ('T','stay_high','Таблица • высокая повторяемость\nи отказ от расширения'),
    ('N','low','Шум • низкая оценка\nповторяемости'),
    ('N','expand','Шум • расширение модели'),
    ('H','expand','Доступный закон • расширение')]):
    labels.append(caption)
    def values(policy):
        return [100*float(data[s,policy,k][stat]) for s in ('11','23','37')]
    a=values('native')
    b=values('fixed')
    assert min(b)==max(b)
    ax.plot([min(a),max(a)],[y+.1]*2,lw=3,color=teal)
    ax.scatter(a,[y+.1]*3,s=55,c=teal,zorder=4)
    ax.scatter(b[:1],[y-.14],s=56,c=orange,zorder=4,marker='D')
    for v,dy,c in [(a,.1,teal),(b,-.14,orange)]:
        label=f'{min(v):.2f}' + (f'–{max(v):.2f}' if max(v)>min(v) else '')+'%'
        right=max(v)>70
        ax.text(min(v)-3 if right else max(v)+3,y+dy,label.replace('.',','),color=c,ha='right' if right else 'left',va='center',fontsize=11)
ax.set(xlim=(-2,102),ylim=(-.48,3.54),yticks=range(4),yticklabels=labels,xticks=range(0,101,20))
ax.tick_params(length=0,colors=navy,labelsize=11,pad=10)
ax.set_axisbelow(True)
ax.grid(axis='x',color='#DDE4E7')
for spine in ax.spines.values():spine.set_visible(False)
for y in (.5,1.5,2.5):ax.axhline(y,c='#E3EAEE',linewidth=.8)
fig.legend(handles=[Line2D([],[],color=c,ls='',marker=m,markersize=8,label=t) for c,m,t in [
    (teal,'o','Свободный выбор, диапазон трёх сетей'),(orange,'D','Заданы 8 повторов и 8 изменений, все три сети')]],
    loc='lower left',bbox_to_anchor=(.027,.007),frameon=False,ncol=2,fontsize=11)
fig.savefig('results/choices.png',dpi=145)
print(matplotlib.__version__)
