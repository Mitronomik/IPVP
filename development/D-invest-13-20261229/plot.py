from model import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','text.color':'#162741',
                     'xtick.color':'#40516a','ytick.color':'#40516a'})
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.2),gridspec_kw={'width_ratios':[1,1.3]})
fig.subplots_adjust(left=.06,right=.97,top=.76,bottom=.22,wspace=.25)
fig.text(.06,.91,'D-invest-13    /    Когда сеть меняет решение',fontsize=19,weight='bold')
ax.set_title('Самостоятельный цикл поиска',loc='left',pad=17,weight='bold',fontsize=13)
bx.set_title('После 16 проб шумового прибора',loc='left',pad=17,weight='bold',fontsize=13)
for a in [ax,bx]:
    a.set_axisbelow(True);a.grid(axis='y',color='#e1e7ec')
    a.set_ylim(0,108);a.set_yticks(range(0,101,25),[str(i)+'%' for i in range(0,101,25)])
    a.tick_params(length=0,pad=6)
for r,color,label in [(0,'#1c7182','Шум'),(1,'#eda54a','Полезен')]:
    y=[float(row['share'])*100 for row in rows('native') if int(row['world'])==r and int(row['seed'])]
    bars=ax.bar(np.arange(3)+.19*(2*r-1),y,.36,color=color,label=label)
    ax.bar_label(bars,labels=[('%.1f'%v).replace('.',',') for v in y],padding=4,fontsize=10)
ax.set_xticks(range(3),['Сеть '+str(s) for s in SEEDS])
ax.legend(frameon=False,loc='upper left',fontsize=10,handlelength=1)
for s,col in zip(SEEDS,('#b85238','#1c7182','#7156a5')):
    z=[a for a in rows('curves') if int(a['seed'])==s and float(a['h'])==.02 and float(a['c'])==.1]
    bx.step(np.arange(65),[100*float(a['cumulative_among_stops']) for a in z],where='post',
            linewidth=2.5,color=col,label=str(s))
bx.step(np.arange(65),[100*float(a['bayes_among_own_stops']) for a in z],where='post',
        linewidth=1.6,color='#27394b',linestyle='--',label='Байес')
bx.legend(frameon=False,ncol=4,loc='center right',bbox_to_anchor=(1,.56),fontsize=9,columnspacing=1)
bx.set_xticks(range(0,65,8));bx.set_xlim(0,64)
fig.text(.06,.092,'Доля всех серий с паузой ≥ 3 отказов и возвратом.\nПо 2 048 серий на каждое начальное состояние.',fontsize=10)
fig.text(.515,.092,'Доля вернувшихся к шагу d среди отказавшихся вначале.\nЦена 0,10. Вероятность смены за шаг 2%.',fontsize=10)
fig.savefig('results/decision.png',dpi=180)
