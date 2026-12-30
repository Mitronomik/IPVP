"""Illustrate the registered metrics from saved trajectories."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import *
prof=rows('trajectories')
ref=rows('curves_references')
fg='#152d42';muted='#465f74';light='#e1e9ee'
plt.rcParams.update({'text.color':fg,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,
                    'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':light})
fig,axs=plt.subplots(2,2,figsize=(13,8.2),dpi=140)
fig.subplots_adjust(top=.80,wspace=.16,hspace=.48,left=.07,right=.97,bottom=.115)
fig.text(.07,.93,'Доступ к памяти после ошибок указателя',fontsize=22,weight='bold')
fig.text(.07,.88,'D-invest-41    /    Правильный адрес, %    /    По 3 072 парных эпизода на условие',color=muted,fontsize=12)
for ax in axs.flat:
    ax.set_ylim(-2,102);ax.set_yticks(range(0,101,25));ax.grid(axis='y',color=light);ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=7)
for a,ax,title in zip(ARMS,axs[0],['Slot  ·  Номер ячейки','Rel  ·  Следовать или инвертировать']):
    ax.set_title(title,loc='left',weight='bold',pad=10)
    for n,off,c in [('H',-.17,'#24629c'),('L',.17,'#cf663c')]:
        v=[100*np.mean([float(r['address']) for r in prof if r['arm']==a and int(r['seed'])==s and r['scenario']==n and int(r['step'])>=8]) for s in SEEDS]
        bar=ax.bar(np.arange(5)+off,v,width=.32,color=c,label='Верность указателя '+('90%' if n=='H' else '10%'))
        ax.bar_label(bar,fmt='%.1f',padding=2,fontsize=9)
    ax.axhline(75,ls='--',color=muted,lw=1)
    ax.set_xticks(np.arange(5),['seed '+str(s) for s in SEEDS])
axs[0,0].legend(loc='upper left',bbox_to_anchor=(-.02,-.16),frameon=False,ncol=2,fontsize=10)
fig.text(.555,.463,'Шаги 9–12   /   Пунктир — порог точности 75%',color=muted,fontsize=10)
for ax,n,title in zip(axs[1],['HL','LH'],['Надёжность падает с 90% до 10%','Надёжность растёт с 10% до 90%']):
    ax.set_title(title,loc='left',weight='bold',pad=10)
    ax.axvspan(6.5,12.3,color='#f2f6f7',zorder=-5)
    ax.axvline(6.5,color=muted,ls='--',lw=1)
    for a,s,c,label in [('Rel',37,'#236393','Rel 37'),('Rel',41,'#cd5930','Rel 41'),('switch',0,'#008875','Смена после ошибки')]:
        sel=[r for r in (prof if s else ref) if r['arm']==a and int(r['seed'])==s and r['scenario']==n]
        vals=[100*np.mean([float(r['address']) for r in sel if int(r['step'])==t]) for t in range(12)]
        ax.plot(np.arange(1,13),vals,'o-',label=label,color=c,lw=2,ms=4)
    ax.set_xlim(.7,12.3);ax.set_xticks(range(1,13))
axs[1,0].legend(loc='upper left',bbox_to_anchor=(-.02,-.16),frameon=False,ncol=3,fontsize=10)
fig.text(.555,.042,'Номер шага   /   Пунктир — смена режима',color=muted,fontsize=10)
fig.savefig('results/overview.png')
