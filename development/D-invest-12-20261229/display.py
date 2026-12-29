"""Descriptive decomposition after the four preregistered decisions."""
from model import *
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
t=rows('timeline')
s=rows('summary')
methods=['net233','net251','net269','filter','window8','empirical','react','always','never','oracle']
colors=['#b74422','#00786d','#4c67ae']
ink='#1d3043'
extra=[];returns=[]
for m in methods:
    for w in REGIMES:
        r=next(r for r in s if r['method']==m and r['world']==w)
        spent=sum(8*float(r[f'probe{k}']) for k in (1,9,17,25))
        extra.append(dict(method=m,world=w,probes_next32=spent,fee_next32=.1*spent,
                     expected_next32=(2*REGIMES[w][1]-1.1)*spent))
        if w in ('NN','NS'):
            d=read(w+'_'+m)
            a=d['first_after'][d['pre']]
            for j in range(13):
                returns.append(dict(method=m,world=w,paused=len(a),delay=j if j else 'beyond12_or_never',
                               count=int((a==j).sum() if j else ((a==0)|(a>12)).sum())))
write('cost32',extra);write('returns',returns)
fig,axs=plt.subplots(1,2,figsize=(13.8,5.4))
fig.subplots_adjust(left=.062,right=.98,top=.74,bottom=.22,wspace=.18)
fig.text(.032,.907,'Когда сеть прекращает проверки и когда возвращается',weight='bold',size=18,color=ink)
fig.text(.033,.824,'Доля оплаченных проб в 2048 историях. Пунктир отмечает скрытую перемену.',size=11,color=ink)
for ax,(w,w0,label) in zip(axs,[('SN','SS','Связь исчезает'),('NS','NN','Связь появляется')]):
    ax.set_title(label,loc='left',pad=11,weight='bold',size=13,color=ink)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#dfe6ed')
    ax.tick_params(length=0,pad=5,colors=ink)
    ax.set_ylim(-.01,1.025);ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(-8,32);ax.set_xticks([-8,-4,0,4,8,12,16,20,24,28,32])
    ax.axvline(.5,ls='--',c=ink,alpha=.7)
    a=np.arange(-8,33)
    def curve(m,env):
        return np.array([float(r['probe']) for r in t if r['world']==env and r['method']==m and -8<=int(r['step'])<=32])
    for m,c in zip(methods[:3],colors):
        ax.plot(a,curve(m,w),lw=2.4,color=c,label='Сеть '+m[3:])
    ax.plot(a,np.mean([curve(m,w0) for m in methods[:3]],0),label='Без перемены, среднее трёх сетей',
            color='#626e78',ls=':',lw=2.2)
    ax.set_xlabel('Шаг относительно перемены. Первый новый шаг — 1',labelpad=9,color=ink)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.018))
fig.savefig('results/search.png',dpi=150)
