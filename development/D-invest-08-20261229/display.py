"""Descriptive plot of paired predictions and sampling across the same panel."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,2,figsize=(11,6),sharex='col')
fig.subplots_adjust(left=.085,right=.97,top=.75,bottom=.16,hspace=.32,wspace=.16)
fig.text(.032,.93,'Что заметила сеть до окончания улучшения?',size=18,weight='bold',color='#162d44')
fig.text(.032,.866,'Средние трёх планировщиков и трёх дат начала. В затенённом интервале наблюдения у пары миров совпадают.',size=10.5,color='#445668')
for j,L in enumerate((6,12)):
    curves=[[],[]]
    for s in (71,83,97):
        for on in (9,17,25):
            for m,name in enumerate((f'long{on}',f't{on}_{L}')):
                with np.load(f'raw/exam{s}_{name}.npz') as u:
                    sl=slice(on-1,on-1+L+8)
                    curves[m].append([u['prediction'][:,sl].mean(0),u['route_own'][:,sl,0].mean(0)])
    for k in (0,1):
        a=axes[k,j]
        a.axvspan(.5,L+.5,color='#e7eef4')
        a.axvline(L+.5,color='#798aa1',lw=1,ls=':')
        for m,(c,lab) in enumerate([('#007268','Улучшение продолжается'),('#c65032','Улучшение закончилось')]):
            v=np.mean(curves[m],0)[k]
            a.plot(np.arange(1,L+9),v,color=c,lw=2,ls='--' if m else '-',marker='o',ms=3,label=lab)
        a.set(xticks=[1,4,7,10,13,16,19],yticks=[0,.25,.5,.75,1],yticklabels=['0%','25%','50%','75%','100%'],ylim=(-.02,1.04))
        a.set_xlim(.5,L+8.5)
        a.grid(axis='y',color='#cbd3df',alpha=.5)
        a.spines[:].set_visible(False);a.tick_params(length=0,pad=5)
        if k==0:a.set_title(f'Общее начало — {L} блоков',fontsize=12,weight='bold',pad=10)
        if j==0:a.set_ylabel(['Прогноз успеха','Частота проверок'][k])
        if k==1:a.set_xlabel('Блок с начала улучшения')
axes[1,0].legend(loc='upper left',bbox_to_anchor=(0,-.31),frameon=False,ncol=2)
fig.savefig('results/contrast.png',dpi=150)
