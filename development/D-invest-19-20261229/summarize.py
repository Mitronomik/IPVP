"""Descriptive displays of the frozen outcomes. All primary decisions in analyze.py."""
from search import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
def main():
    groups=[];finals=rows('finals');pairs=rows('paired');cross=rows('crosses');edits=rows('edits')
    ep={v['policy']:v for v in rows('summary')}
    for a in METHODS:
        f=[r for r in finals if r['key'][0]==a]
        x=[ep[r['key']+'_open'] for r in f]
        d=[ep[r['key']+'_deprived'] for r in f]
        avg=lambda data,name:np.mean([float(r[name]) for r in data])
        groups.append(dict(method=a,positive=sum(r['positive']=='True' for r in f),J=avg(f,'final_J'),
                      opened=avg(f,'final_open'),sealed=avg(f,'closed'),exam=avg(x,'weighted'),
                      deprived=avg(d,'weighted'),full=sum(r['all']=='True' for r in x),
                      cross_chosen=sum(r['hybrid']=='True' for r in f)))
    write('groups',groups)
    passed=[r for r in cross if r['witness']=='True']
    total=[]
    for label,check in [
        ('above_parents',lambda r:r['simple']=='True'),('above_parents_and_root_in_both',lambda r:r['strong']=='True'),
        ('two_useful',lambda r:r['witness']=='True'),('first_appearance',lambda r:r['witness']==r['novel']=='True'),
        ('record',lambda r:r['witness']==r['record']=='True'),('winner',lambda r:r['witness']==r['champion']=='True'),
        ('selected',lambda r:r['witness']==r['final']=='True')]:
        u=[r for r in cross if check(r)]
        total.append(dict(stage=label,events=len(u),seeds=len({r['seed'] for r in u})))
    write('witness_summary',total)
    print(groups,total)
    plt.rcParams.update({'text.color':'#122d43','axes.labelcolor':'#243e52','font.size':10,
                  'xtick.color':'#314b60','ytick.color':'#314b60','axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.8),gridspec_kw={'width_ratios':[1.18,1]})
    fig.subplots_adjust(left=.085,right=.97,bottom=.22,top=.75,wspace=.31)
    fig.text(.04,.905,'D-invest-19    /    Что даёт скрещивание?',fontsize=19,weight='bold')
    fig.text(.04,.84,'В каждом повторе три способа поиска начинали с одного предка и получали одинаковый бюджет.',fontsize=11)
    colors=['#06776d','#335bb6','#bd4a2d']
    for a,name,c,off in zip('SMX',['Одна линия','Четыре линии','Со скрещиванием'],colors,[-.19,0,.19]):
        j=[float(r['final_J']) for r in finals if r['key'][0]==a]
        ax.scatter(np.arange(12)+off,j,color=c,label=name,s=34)
    ax.legend(loc='lower left',bbox_to_anchor=(-.05,-.38),frameon=False,ncol=3,fontsize=9,columnspacing=.8,handletextpad=.2)
    ax.set_xticks(np.arange(12),list(SEEDS),fontsize=9)
    ax.set_ylabel('Ожидаемая прибыль J')
    ax.set_title('Результат финального отбора',loc='left',weight='bold',pad=14)
    if passed:
        r=passed[0]
        print('First',r)
        idx=lambda q:all(q[k]==r[k] for k in ('seed','gen','row'))
        print([q for q in edits if idx(q)])
        sq=next(q for q in rows('squares') if idx(q))
        print(sq)
        items=['P_J','Q_J','child_J','right_only_J','left_only_J','neither_J']
        values=[float((r if col in r else sq)[col]) for col in items]
        labels=['Родитель L','Родитель R','Потомок','Откат L','Откат R','Откат обоих']
        bx.barh(range(6),values,color=['#64798b','#64798b','#bd4a2d','#84abb9','#84abb9','#84abb9'],height=.65)
        bx.set_yticks(range(6),labels);bx.invert_yaxis()
        bx.axvline(0,color='#68798e',lw=.8)
        m=max(abs(v) for v in values)
        bx.set_xlim(min(0,min(values))-.02*m,max(values)+.29*m)
        for i,v in enumerate(values):
            bx.text(max(0,v)+.015*m,i,f'{v:.4f}'.replace('.',','),va='center',fontsize=9)
        bx.set_title(f"Первый строгий случай · {r['seed']} / поколение {r['gen']}",loc='left',weight='bold',pad=14)
        bx.set_xlabel('Ожидаемая прибыль J')
        fig.text(.575,.065,'Откат возвращает исходное значение одного гена линии.',fontsize=9)
    else:
        rates=[int(r['events']) for r in total[:3]]
        bx.barh(range(3),rates,color=colors)
        bx.set_yticks(range(3),['Выше обоих','И предка','Два вклада'])
        bx.set_title('Ступени проверки',loc='left',weight='bold')
    ax.set_axisbelow(True);ax.grid(axis='y',color='#dbe3eb',lw=.65)
    fig.savefig('results/lineages.png',dpi=150)
if __name__=='__main__':main()
