import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import rows
D=rows('summary');C=rows('criteria')
ink='#132F48';teal='#00796E';orange='#BB4B19';gray='#627789';pale='#E1E9EB'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':ink,'font.family':'DejaVu Sans'})
fig=plt.figure(figsize=(12,7.2))
fig.text(.04,.925,'D-invest-48    /    Когда сети помогают два способа чтения?',size=19,weight='bold')
fig.text(.04,.868,'Точность выбора адреса за 12 решений  ·  3 072 общие основы на каждый стабильный режим  ·  5 сетей на интерфейс',size=11,color=gray)
def clean(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis='x',color=pale)
    ax.tick_params(length=0,pad=6)
for i,a in enumerate(('Slot','Rel')):
    ax=fig.add_axes([.232+i*.39,.51,.315,.26]);clean(ax)
    ax.set_title(a+('   /   выбор адреса' if i==0 else '   /   выбор операции'),loc='left',size=13,weight='bold',pad=11)
    for y,p,c in zip(range(4,-1,-1),'OHYGW',[gray,gray,gray,teal,ink]):
        v=100*float(next(r['stable'] for r in D if r['arm']==a and r['policy']==p))
        ax.barh(y,v-50,left=50,height=.54,color=c)
        ax.text(v+.45,y,f'{v:.2f}%'.replace('.',','),va='center',color=c,weight='bold')
    ax.set_xlim(50,82.5);ax.set_xticks([50,60,70,80],['50%','60%','70%','80%'])
    ax.set_yticks(range(4,-1,-1),['Исходное чтение','Чтение из D47','Перепутанные награды','Обученный выбор','Правило по награде'] if i==0 else [])
fig.text(.04,.388,'Чей совет сеть выбирала при разногласии, если свидетельства поддерживали…',size=14,weight='bold')
for i,(k,l) in enumerate([('chooseO','…исходный выход'),('chooseH','…выход из D47')]):
    ax=fig.add_axes([.232+i*.39,.16,.315,.148]);clean(ax)
    ax.set_title(l,loc='left',fontsize=11,pad=5)
    ax.set_xlim(0,100);ax.set_ylim(-.5,1.55)
    for y,a in enumerate(('Rel','Slot')):
        vals=[100*float(r[k]) for r in C if r['arm']==a]
        ax.scatter(vals,[y+(j-2)*.113 for j in range(5)],s=38,color=[orange if v<=65 else teal for v in vals],clip_on=False)
    ax.set_yticks([0,1],['Rel','Slot'] if i==0 else [])
    ax.axvline(65,ls='--',color=gray,lw=1)
    ax.set_xticks([0,25,50,65,80,100],[str(n)+'%' for n in (0,25,50,65,80,100)])
fig.text(.04,.052,'Точка — доля решений в пользу указанного выхода у одной сети. Для зачёта требовалось больше 65% с обеих сторон.',size=10,color=gray)
fig.savefig('results/overview.png',dpi=150)
