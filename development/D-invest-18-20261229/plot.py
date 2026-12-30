"""Descriptive displays of the frozen criteria. No use in selection."""
from search import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'text.color':'#122d43','axes.labelcolor':'#243e52','font.size':10,
                  'xtick.color':'#314b60','ytick.color':'#314b60','axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(12,7.5),gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.085,right=.97,bottom=.125,top=.81,wspace=.24,hspace=.52)
fig.text(.04,.925,'D-invest-18    /    Что добавляет наследование?',fontsize=19,weight='bold')
fig.text(.04,.87,'Слева — разность ожидаемой прибыли финалистов в каждой паре. Справа — доля прибыльных предложений.',fontsize=11)
fig.text(.04,.04,'Ветви B и U справа сравниваются по строкам 8–55. Заливка отмечает поколения 2–6 и 11–15. Ноль слева означает ничью.',fontsize=9.6)
colors=['#06776d','#335bb6']
red='#bd4a2d'
sums=[];groups=[]
for row,(a,b,title) in enumerate([('C','R','Свободные веса'),('B','U','Заданная форма правила')]):
    ax,bx=axes[row];color=colors[row]
    p=[v for v in rows('paired') if v['pair']==a+b]
    d=[float(v['delta']) for v in p]
    x=np.arange(len(d))
    ax.axhline(0,color='#638292',lw=1)
    ax.bar(x,d,color=[color if v>=0 else red for v in d],width=.68)
    ax.scatter([j for j,z in enumerate(d) if z==0],[0]*d.count(0),color='#65778b',s=17,zorder=4)
    ax.set_xticks(x,[r['seed'] for r in p],fontsize=9)
    ax.set_title(f'{title}   /   {a} − {b}',loc='left',weight='bold',pad=10)
    ax.set_ylabel('Разность J')
    ax.set_ylim(min(min(d)*1.2,-.04),max(max(d)*1.2,.04))
    for j in (2,11):bx.axvspan(j-.5,j+4.5,color='#edf2f7')
    for key,c,txt in ((a,color,'с наследованием'),(b,red,'перебор')):
        r=[v for v in rows('generations') if v['key'][0]==key]
        rates=[]
        for i in range(1,16):
            parts=[q for q in r if int(q['gen'])==i]
            ratio=lambda f,l: sum(int(v[f]) for v in parts)/sum(int(v[l]) for v in parts)
            rates.append(100*ratio('profitable','scope'))
            groups.append(dict(arm=key,generation=i,percent=rates[-1],
                 fresh_percent=100*ratio('fresh_profitable','fresh') if sum(int(v['fresh']) for v in parts) else '',
                 mean_champion_J=np.mean([float(v['champ_J']) for v in parts])))
        bx.plot(range(1,16),rates,color=c,label=key+'  '+txt,marker='o',ms=4,lw=2)
        finals=[q for q in rows('finals') if q['key'][0]==key]
        controls={v['policy']:v for v in rows('summary')}
        op=[controls[v['key']+'_open'] for v in finals]
        dep=[controls[v['key']+'_deprived'] for v in finals]
        avg=lambda k:np.mean([float(t[k]) for t in finals])
        funds=lambda zz:np.mean([float(t['weighted']) for t in zz])
        sums.append(dict(arm=key,profitable=sum(v['positive']=='True' for v in finals),stop=sum(v['gen']=='0' for v in finals),
            J=avg('J'),opened=avg('open'),sealed=avg('sealed'),early=avg('early'),late=avg('late'),
            actual=funds(op),deprived=funds(dep),full=sum(v['all']=='True' for v in op),archive_best=avg('archive_max')))
    bx.set_title('Прибыльные предложения, %',loc='left',weight='bold',pad=10)
    bx.set_xticks([1,3,5,7,9,11,13,15])
    bx.set_xlim(.7,15.3)
    bx.set_ylim(bottom=0,top=bx.get_ylim()[1]*1.3)
    bx.legend(frameon=False,loc='upper left',ncol=2,fontsize=9)
    for sp in (ax,bx):
        sp.set_axisbelow(True);sp.grid(axis='y',color='#dbe3eb',lw=.6)
    if row==1:
        bx.set_xlabel('Поколение')
        ax.set_xlabel('Номер парного повтора')
fig.savefig('results/inheritance.png',dpi=150)
write('group_curves',groups);write('group_summary',sums)
