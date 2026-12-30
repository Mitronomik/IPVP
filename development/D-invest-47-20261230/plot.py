"""Reproduce the two D47 contrasts from the saved criteria."""
from core import rows
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans'})
dark='#172E46';muted='#465C70';teal='#007367';rust='#BD4922';navy='#284E82'
fig=plt.figure(figsize=(13,7.3),facecolor='white')
fig.text(.055,.923,'D-invest-47   /   Цена замены слоя выбора действий',weight='bold',size=22,color=dark)
fig.text(.055,.855,'Rel  ·  пять замороженных GRU  ·  26 переобученных параметров в каждой сети',size=13,color=muted)
left=fig.add_axes([.103,.237,.342,.421])
right=fig.add_axes([.573,.237,.36,.421])
for ax,start,head,sub in [(left,.055,'Две противоположные истории','Доля пар с верным ответом в обеих ветвях'),
                          (right,.53,'Свободная игра с первого шага','Изменение точности по адресу, процентные пункты')]:
    fig.text(start,.773,head,color=dark,weight='bold',fontsize=15)
    fig.text(start,.718,sub,color=muted)
    ax.set_ylim(4.5,-.5)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=8,colors=muted)
    ax.grid(axis='x',color='#DAE2EB',lw=.8)
rr=[r for r in rows('criteria') if r['arm']=='Rel']
left.set_xticks([0,25,50,75,100],['0','25','50','75','100%'])
left.set_xlim(0,120)
right.set_xticks([-20,-10,0,10,20,30],['−20','−10','0','+10','+20','+30'])
right.set_xlim(-26,43)
right.axvline(0,color=dark,lw=.8)
for ax in [left,right]:
    ax.set_yticks(range(5),[r['seed'] for r in rr],weight='bold',fontsize=12,color=dark)
for i,r in enumerate(rr):
    for j in [0,1]:
        y=i+(j-.5)*.352
        v=100*float(r[('joint6','joint8')[j]])
        left.barh(y,v,height=.303,color=[navy,teal][j])
        left.text(v+2,y,('%.1f'%v).replace('.0','').replace('.',',')+'%',va='center',color=dark,fontsize=10)
        v=100*float(r[('deltaF','deltaI')[j]])
        right.barh(y,v,height=.303,color=[teal,rust][int(v<0)])
        right.text(v+(1 if v>=0 else -1),y,('%+.1f'%v).replace('.',','),ha='left' if v>=0 else 'right',va='center',color=dark,fontsize=10)
left.legend(handles=[Patch(color=navy,label='6 исходов'),Patch(color=teal,label='8 исходов')],loc='upper center',bbox_to_anchor=(.47,-.135),frameon=False,ncol=2)
fig.text(.53,.139,'Верхняя полоса — следовать указателю выгодно (F).\nНижняя — выгодно инвертировать (I).',color=muted,fontsize=10.4,va='top')
fig.text(.055,.043,'Слева перед новым выбором добавлен ещё один успех старой операции. Справа для каждого режима использованы 3 072 основы по 12 решений.',color=muted,fontsize=10.1)
fig.savefig('results/overview.png',dpi=150)
