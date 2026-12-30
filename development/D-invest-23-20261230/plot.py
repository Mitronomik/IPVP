import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
def get(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
rows={r['policy']:r for r in get('summary')}
d=[r for r in get('distribution') if r['policy']=='R']
ink='#17324a';teal='#087d74';mid='#6484a1';sand='#c65a39'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11})
fig,(a,b)=plt.subplots(1,2,figsize=(13,5.6),gridspec_kw={'width_ratios':[1,1.25]})
fig.subplots_adjust(left=.06,right=.95,top=.75,bottom=.2,wspace=.51)
fig.text(.06,.91,'D-invest-23    /    Сколько оставить на проверку лидера?',size=19,weight='bold')
fig.text(.06,.845,'576 задач × 5 инициализаций    •    63 стратегии в каждой задаче    •    40 дополнительных пар наблюдений',size=11)
a.set_title('Решения сети',loc='left',pad=12,weight='bold')
a.bar(range(5),[float(x['share'])*100 for x in d],color=teal,width=.68)
a.bar(0,279/28.8,color='#aec0cc',width=.68)
for i,r in enumerate(d):
    y=float(r['share'])*100
    a.text(i,y+.7,f'{y:.1f}%'.replace('.',','),ha='center',weight='bold')
a.set_xticks(range(5),[r['reserve'] for r in d]);a.set_ylim(0,36)
a.set_xlabel('Пар в резерве',labelpad=9)
a.set_yticks([0,10,20,30],['0','10%','20%','30%'])
b.set_title('Средняя прибыль после оплаты',loc='left',pad=12,weight='bold')
order=['N20','N30','N40','R','N10','Shuffle','Greedy0','N0','Bypass']
names=['Резерв 20','Резерв 30','Резерв 40','Выбор сети','Резерв 10','Перестановка','Greedy без резерва','Поиск N без резерва','Сеть без права вето']
vals=[float(rows[m]['net']) for m in order]
b.barh(range(len(vals)),vals,color=[teal if m=='R' else sand if m=='Bypass' else mid for m in order],height=.64)
b.axvline(0,color=ink,lw=.8);b.invert_yaxis()
b.set_xlim(-.009,.044)
b.set_yticks(range(len(vals)),names);b.get_yticklabels()[3].set_weight('bold')
b.set_xticks([0,.01,.02,.03,.04]);b.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.2f}'.replace('.',',')))
for i,v in enumerate(vals):
    b.text(max(0,v)+.0008,i,f'{v:+.5f}'.replace('.',','),va='center',fontsize=10,weight='bold' if i==3 else 'normal')
for ax in [a,b]:
    ax.spines[:].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y' if ax is a else 'x',color='#d9e3ea');ax.tick_params(length=0,pad=6)
fig.text(.06,.04,'Серый участок в столбце 0 — 279 случаев, когда после разведки не осталось кандидата с положительным прогнозом.',fontsize=10)
fig.savefig('results/reserve.png',dpi=160)
