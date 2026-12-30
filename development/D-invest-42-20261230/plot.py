from core import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(13,5.7),dpi=140)
fig.subplots_adjust(left=.085,right=.97,bottom=.22,top=.72,wspace=.31)
fg='#102c43';grey='#445e72'
s=rows('summary')
sub=[next(r for r in s if (r['mode'],r['arm'])==t) for t in [('Change','Slot'),('Change','Rel'),('Ref','switch')]]
fig.text(.035,.90,'Возврат доверия при двух продолжениях одной истории',fontsize=20,weight='bold',color=fg)
fig.text(.035,.82,'Доля решений довериться на последнем шаге среди тех, кто уже отвергал указатель, %',fontsize=13,color=grey)
for ax in axs:
    ax.set_xlim(0,104);ax.set_xticks(range(0,101,25));ax.set_axisbelow(True)
    ax.grid(axis='x',color='#d9e3ea');ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,colors=grey)
    ax.set_yticks([2,1,0],['Slot','Rel','Смена после\nошибки'])
for ax,title,metric,color in zip(axs,['Указатель снова надёжен','Указатель остался ненадёжным'],['LH_revised','LH_false'],['#117b74','#c75531']):
    ax.set_title(title,fontsize=15,loc='left',pad=12,color=fg)
    v=[100*float(r[metric]) for r in sub]
    b=ax.barh([2,1,0],v,.57,color=color)
    for i,t in enumerate(v):
        ax.text(t-2 if t>25 else t+2,2-i,f'{t:.1f}'.replace('.',','),ha='right' if t>25 else 'left',
                color='white' if t>25 else fg,va='center',weight='bold',fontsize=12)
fig.text(.035,.094,'До смены от указателя отказались лишь в 6,08% случаев у Slot и 3,56% у Rel. У простого правила — в 87,57%.',fontsize=11,color=fg)
fig.text(.035,.042,'D-invest-42    /    5 стартов на интерфейс    /    3 072 основы × 4 момента смены    /    Группы у политик различаются',fontsize=10,color=grey)
fig.savefig('results/overview.png')
