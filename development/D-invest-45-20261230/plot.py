"""Plot prespecified comparisons from the archived tables."""
from core import rows
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import to_rgb
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
ink='#102B42'
muted='#425D72'
teal='#006C68'
fig=plt.figure(figsize=(13,7.6),facecolor='white')
fig.text(.05,.926,'D-invest-45   /   Когда сеть возвращается к первому ответу',color=ink,size=21,weight='bold')
fig.text(.05,.869,'A — альтернатива первоначальному выбору.  B — первоначальное предпочтение сети.',color=muted,size=13)
def cell(x,y,w,h,r):
    col=tuple(.963*(1-r)+c*r for c in to_rgb(teal))
    fig.add_artist(FancyBboxPatch((x-w/2,y-h/2),w,h,transform=fig.transFigure,
                              boxstyle='round,pad=0.001,rounding_size=0.008',facecolor=col,linewidth=0))
    num=(f'{100*r:.1f}' if r not in [0,1] else f'{100*r:.0f}').replace('.',',')
    fig.text(x,y,num+'%',fontsize=13.2,ha='center',va='center',weight='bold',color='white' if r>.58 else ink)
def label(x,y,t):
    fig.text(x,y,t,ha='center',va='center',color=muted,fontsize=11.2)
fig.text(.05,.776,'Свободная игра',size=16,color=ink,weight='bold')
fig.text(.05,.726,'Доля решений в пользу выгодной операции',color=muted)
fig.text(.55,.776,'Проверка с заданным опытом',size=16,color=ink,weight='bold')
fig.text(.55,.726,'Как часто Rel выбирают A после двух пар за неё',color=muted)
for i,t in enumerate(['A → A','A → B','B → B','B → A']):label(.21+.08*i,.652,t)
d=rows('free_summary')
for i,(title,arm,pol) in enumerate([('Slot','Slot','native'),('Rel','Rel','native'),('После ошибки¹','Rel','switch'),('Фильтр²','Rel','mixture')]):
    y=.575-.1*i
    fig.text(.05,y,title,va='center',size=11,color=ink)
    for j,(s,m) in enumerate([('A','stay'),('A','flip'),('B','stay'),('B','flip')]):
        r,=[r for r in d if r['arm']==arm and r['policy']==pol and r['seed']=='all' and r['k']=='all' and r['T']==s]
        cell(.21+.08*j,y,.073,.085,float(r[m+'_rate']))
for j,cut in enumerate([4,6,8]):label(.76+.077*j,.652,'k = '+str(cut))
for i,(name,cond) in enumerate([('До новой пары','before'),('Оба успешны','N'),('Только B успешна','C'),('Только A успешна','E')]):
    y=.575-.1*i
    fig.text(.55,y,name,va='center',size=11,color=ink)
    for j,cut in enumerate([4,6,8]):
        r,=[r for r in rows('timing') if r['arm']=='Rel' and r['T']=='A' and r['branch']==cond and int(r['k'])==cut and r['lag']!='4']
        cell(.76+.077*j,y,.07,.085,float(r['choose_T']))
fig.text(.05,.153,'Стрелки показывают выгодную операцию до и после развилки.\nВыбор измерен после трёх новых выплат. ¹ Смена после ошибки.\n² Байесовский фильтр с возможной сменой режима. Оба стартуют как Rel.',va='top',color=muted,size=9.4,linespacing=1.5)
fig.text(.55,.153,'k — число исходов до новой пары. После k = 6 оба исхода\nпопадают внутрь одного блока обучения. В каждой ячейке\n5 сетей и 2 порядка, это зависимые наблюдения.',va='top',color=muted,size=9.4,linespacing=1.5)
fig.savefig('results/overview.png',dpi=150)
