"""Plot retained traces, matched reactivation and the free game, without new trials."""
from core import rows
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
ink='#152f47';accent='#066D67';warm='#C05A26';muted='#465F74'
fig=plt.figure(figsize=(12.5,7.8),facecolor='white')
plt.rcParams.update({'font.size':11,'text.color':ink,'font.family':'DejaVu Sans'})
fig.text(.052,.93,'D-invest-46    /    Что осталось после возврата к первому ответу?',size=20,weight='bold')
fig.text(.052,.867,'Ранний опыт можно прочитать из состояния Rel. В проверенных продолжениях его смена не изменила действия.',size=11.5,color=muted)
q=rows('returned')
for i,(a,color) in enumerate([('Rel',accent),('Slot',warm)]):
    x=.055+i*.477
    r,=[r for r in q if r['arm']==a and r['seed']=='pooled']
    n=int(r['n'])
    fig.text(x,.784,a+'   ·   '+str(n)+' сопоставленных контекстов',weight='bold',size=14)
    ax=fig.add_axes([x,.368,.412,.376]);ax.set_xlim(0,115);ax.set_ylim(-.12,3.98)
    ax.axis('off')
    props=[('Декодер распознал ранние свидетельства',int(r['hidden']),2*n),
           ('Смена истории изменила хотя бы одно действие¹',int(r['flipAB']),n),
           ('Избирательный возврат без новой ошибки²',int(r['selective']),n)]
    for j,(label,num,den) in enumerate(props):
        y=3.12-1.28*j
        pct=100*num/den
        ax.text(0,y+.34,label,size=10.6)
        ax.barh(y,100,color='#EAF0F2',height=.32)
        ax.barh(y,pct,color=color,height=.32)
        ax.text(102,y,(f'{pct:.2f}%' if pct else '0%').replace('.',','),va='center',color=color,size=10.7,weight='bold')
        ax.text(0,y-.39,f'{num} из {den}',size=9.7,color=muted)
fig.text(.055,.327,'Свободная игра    /    Повторный выбор альтернативы за три шага после отката',weight='bold',fontsize=13.8)
for i,a in enumerate(('Rel','Slot')):
    r,=[r for r in rows('natural') if (r['world'],r['seed'],r['arm'])==('A','all',a)]
    n=int(r['qualified'])
    fig.text(.055,.246-i*.062,f'{a}  ·  {n:,}'.replace(',',' '),weight='bold')
    ax=fig.add_axes([.174,.237-i*.062,.765,.043]);ax.set_xlim(0,n);ax.axis('off')
    origin=0
    for v,col,lab in zip(('unaided','prompted','none'),(accent,'#345673','#DDE5E9'),('До ошибки','После ошибки','Без возврата')):
        w=int(r[v])
        if w>0:
            ax.barh(0,w,left=origin,color=col)
            ax.text(origin+w/2,0,(lab+' '+f'{100*w/n:.1f}%').replace('.',','),color='white' if v!='none' else ink,ha='center',va='center',fontsize=9.6)
        origin+=w
fig.text(.055,.105,'¹ Сравнение двух историй с противоположными свидетельствами на всех 32 продолжениях. Для декодера у каждой пары две метки.\n² Возврат только после свидетельств за альтернативу при пяти успехах подряд. Доли объединяют зависимые наблюдения пяти сетей.',color=muted,fontsize=9.9,va='top',linespacing=1.5)
fig.savefig('results/overview.png',dpi=155)
