"""Visualization of the prespecified tests only."""
from model import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def native(name):
    return {r['arm']:r for r in rows(name) if r['mode']=='own'}
summary=native('summary');pr=native('probes')
x=rows('curves')
ink='#122e45';grey='#496479';teal='#007666';red='#b9472a';fog='#e2e8ec'
colors=[grey,'#4279af','#c08220',teal]
labels=['C   Своя память','M   Журнал','S   Сигнал','MS   Оба']
fig,(a,b)=plt.subplots(1,2,figsize=(14.5,6.6),gridspec_kw={'width_ratios':[1.1,1]})
fig.subplots_adjust(left=.069,right=.962,top=.75,bottom=.245,wspace=.25)
fig.text(.032,.93,'ИПВП-D    /    D-INVEST-37                    20 СЕТЕЙ     •     768 ОСНОВ     •     6 ПЕРЕСТАНОВОК',fontsize=11,color=teal,weight='bold')
fig.text(.032,.835,'Найти источник и пересмотреть старые свидетельства — разные задачи',fontsize=21,color=ink,weight='bold')
for ax,title in [(a,'Выбор прямого источника после розыгрыша'),(b,'Правильное решение в обеих историях пары')]:
    ax.set_title(title,fontsize=14,color=ink,loc='left',pad=17,weight='bold')
    ax.tick_params(length=0,pad=7,labelcolor=grey,labelsize=11)
    for s in ax.spines.values():s.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=fog)
    ax.set_ylim(0,104)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
for arm,label,c in zip(ARMS,labels,colors):
    vals=[100*np.mean([float(r['direct']) for r in x if r['arm']==arm and r['mode']=='own' and r['regime'].startswith('R') and int(r['step'])==j]) for j in range(6,12)]
    a.plot(range(1,7),vals,color=c,lw=2.4,marker='o',ms=5,label=label)
a.axhline(100/3,color=grey,ls='--',lw=1)
a.set_xticks(range(1,7))
a.set_xlabel('Номер решения после нового назначения ролей',color=grey,labelpad=10)
a.legend(loc='lower left',ncol=2,frameon=False,fontsize=10,labelcolor=ink)
for i,arm in enumerate(ARMS):
    for j,(key,c) in enumerate([('early_paired6',teal),('early_joint7',red)]):
        v=float(pr[arm][key])*100;loc=i-.18+.36*j
        b.bar(loc,v,width=.32,color=c)
        b.text(loc,v+2,('%.1f'%v).replace('.',',')+'%',ha='center',color=c,fontsize=11,weight='bold')
b.set_xticks(range(4),ARMS)
fig.text(.035,.113,'Пунктир — случайный выбор. Сигнал сообщает, сохраняются ли роли.',fontsize=10,color=grey)
fig.text(.035,.073,'Журнал отмечает прошлые ошибки каждого источника.',fontsize=10,color=grey)
fig.text(.537,.122,'■  Изменилась ранняя ошибка при стабильном мире',fontsize=11,color=teal,weight='bold')
fig.text(.537,.08,'■  Изменился режим при одинаковой истории',fontsize=11,color=red,weight='bold')
fig.text(.537,.035,'Для C и M режим скрыт. Совместный успех во второй паре невозможен.',fontsize=10,color=grey)
fig.savefig('results/overview.png',dpi=150)
