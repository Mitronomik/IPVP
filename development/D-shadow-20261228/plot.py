"""Descriptive plot of the observed paths and conditional errors."""
from audit import table,ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def draw():
    plt.rcParams.update({'svg.hashsalt':'D-shadow-01','svg.fonttype':'path','font.family':'DejaVu Sans'})
    ink='#172F43'; teal='#006E68'; red='#B14427'; gray='#5F7182'
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.9),gridspec_kw={'width_ratios':[1.02,1]})
    fig.subplots_adjust(left=.075,right=.965,top=.715,bottom=.225,wspace=.28)
    fig.text(.067,.914,'Когда повтор выглядит как новое доказательство',fontsize=20,color=ink,weight='bold')
    fig.text(.068,.84,'В обоих случаях сеть получает одинаковые ответы в пользу B. Меняется только независимость измерений.',fontsize=11,color=gray)
    for a in (ax,bx):
        a.set_axisbelow(True)
        a.tick_params(length=0,pad=7,colors=gray,labelsize=10)
        a.spines[:].set_visible(False)
    ax.set_title('Оценка вероятности B',fontsize=13,loc='left',weight='bold',color=ink,pad=14)
    ax.set_xlim(-.12,4.23)
    ax.set_ylim(0,1.05)
    ax.set_xticks(range(5))
    ax.set_yticks([.2,.5,.8,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y',color='#dfe6ea')
    ax.set_xlabel('Подтверждения подряд',color=gray,labelpad=9)
    rows=table('paths')
    for env,col in [('independent',teal),('copy',red)]:
        path=[r for r in rows if r['env']==env and r['rep']=='1' and r['path'] in ['start','S+','S+S+','S+S+S+','S+S+S+S+']]
        ax.plot(range(5),[float(r['true_posterior']) for r in path],color=col,lw=3,marker='o',ms=6)
    ax.plot(range(5),[float(r['net_B']) for r in path],ls='none',marker='o',mfc='white',mec=ink,mew=1.6,ms=5)
    ax.text(1.95,.961,'Независимые',fontsize=10,color=teal,weight='bold',ha='center')
    ax.text(2.98,.39,'Копии одного ответа',fontsize=10,color=red,ha='center',weight='bold')
    ax.annotate('Переход к B',xy=(2,.8),xytext=(2.28,.658),fontsize=9.6,color=ink,arrowprops=dict(arrowstyle='->',color=ink))
    bx.set_title('Ошибки, когда верна A',fontsize=13,loc='left',weight='bold',color=ink,pad=14)
    bx.set_ylim(-.6,1.85)
    bx.set_xlim(0,.26)
    bx.set_xticks([0,.05,.1,.15,.2])
    bx.xaxis.set_major_formatter(PercentFormatter(1))
    bx.grid(axis='x',color='#dfe6ea')
    bx.set_yticks([])
    rr=table('rates')
    for j,key in enumerate(['false_ever','false_final']):
        bx.text(.001,1.56-j*1.25,('Хотя бы один раз' if not j else 'В конце эпизода'),color=ink,fontsize=11)
        for k,(env,col) in enumerate([('independent',teal),('copy',red)]):
            r=next(r for r in rr if r['env']==env and r['method']=='net1' and r['metric']==key)
            p=float(r['rate']); h=1.285-j*1.25-k*.31
            bx.barh(h,p,height=.21,color=col)
            bx.text(p+.005,h,('%0.2f%%'%(100*p)).replace('.',','),color=col,va='center',fontsize=10,weight='bold')
    fig.text(.068,.08,'Слева полые точки показывают оценку сети 1, линии — расчёт с известным механизмом ошибок.',fontsize=10,color=gray)
    fig.text(.068,.042,'Справа показаны доли среди 13 111 эпизодов с законом A. Все три сети дали одинаковые доли.',fontsize=10,color=gray)
    fig.savefig(ROOT/'results'/'evidence.svg',metadata={'Date':None})
if __name__=='__main__':draw()
