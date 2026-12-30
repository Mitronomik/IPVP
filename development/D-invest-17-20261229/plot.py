from learn import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import gzip,json
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'text.color':'#142d42','axes.labelcolor':'#324b61','font.size':10,
                  'xtick.color':'#324b61','ytick.color':'#324b61','axes.spines.top':False,'axes.spines.right':False})
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.6),gridspec_kw={'width_ratios':[1.1,1]})
fig.subplots_adjust(left=.095,right=.973,bottom=.18,top=.76,wspace=.27)
fig.text(.035,.917,'D-invest-17    /    Когда платная проверка окупается',fontsize=18,weight='bold')
fig.text(.035,.853,'Одна сеть 6–8–1 на запуск   •   1 024 кандидата в каждом поиске   •   80% миров остаются шумом',fontsize=11)
p=rows('decision')
for i,r in enumerate(p):
    col={'A':'#68798e','B':'#137f78','C':'#335db5'}[r['net'][0]]
    y=10-i-i//3
    x=float(r['exact_open'])
    ax.barh(y,x,color=col,height=.64)
    ax.text(x+.04,y,f'{x:.3f}'.replace('.',','),va='center',color=col,weight='bold')
ax.set_yticks([10-i-i//3 for i in range(9)],[v['net'] for v in p])
ax.set_xlim(0,1.9);ax.set_xticks([0,.5,1,1.5],['0','0,5','1','1,5'])
ax.set_axisbelow(True);ax.grid(axis='x',color='#dbe3eb')
ax.set_title('Ожидаемая прибыль за 128 раундов',loc='left',pad=12,weight='bold')
ax.set_xlabel('Открытая связь, среднее по 81 дате')
v=np.array(json.load(gzip.open('raw/rational.json.gz'))['C389']['params']['gaps'][0]).reshape(10,10)[:9,:9]
cm=LinearSegmentedColormap.from_list('teal',['#124a65','#63b5ae','#f5ede1'])
cm.set_over('#e1e4eb')
bx.imshow(v,cmap=cm,vmin=1,vmax=33,origin='lower')
for i in range(9):
    for j in range(9):
        x=v[i,j]
        bx.text(j,i,str(x) if x<=33 else '∞',ha='center',va='center',color='white' if x<12 else '#172d48')
bx.set_xticks(range(9));bx.set_yticks(range(9))
bx.set_xlabel('Предпоследний результат K');bx.set_ylabel('Последний результат K')
bx.set_title('C389   /   Интервал до следующей пробы',pad=12,weight='bold')
fig.text(.035,.045,'A — отбор по выигрышу     B — заданная форма правила     C — разнообразие     •     1 — сразу,  ∞ — прекратить поиск',fontsize=10)
fig.savefig('results/discovery.png',dpi=155)
