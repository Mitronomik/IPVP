from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','text.color':'#162741',
                     'xtick.color':'#40516a','ytick.color':'#40516a'})
fig,(ax,bx)=plt.subplots(1,2,figsize=(12.2,5.25),gridspec_kw={'width_ratios':[1.03,1]})
fig.subplots_adjust(left=.07,right=.97,top=.75,bottom=.22,wspace=.25)
fig.text(.065,.91,'D-invest-16    /    Прибыль и зависимость от даты восстановления',fontsize=17,weight='bold')
for a in [ax,bx]:
    a.set_axisbelow(True);a.grid(axis='y',color='#dfe6ec')
    a.tick_params(length=0,pad=6)
ax.set_title('Средняя награда за эпизод',loc='left',pad=17,weight='bold',fontsize=12)
colors=['#197968','#bb5737']
labels=['J','U','F','Стат.\nправило','D15']
for i,t in enumerate(('main','shift')):
    data={a['policy']:float(a['weighted']) for a in rows('summary') if a['test']==t}
    vals=[data[k] for k in ('J_open','U_open','F_open','likelihood','317_open')]
    bars=ax.bar(np.arange(5)+.195*(2*i-1),vals,.36,color=colors[i],label=['Исходные даты','Сдвиг +8'][i])
    ax.bar_label(bars,labels=[('%.2f'%v).replace('.',',') if v else '0' for v in vals],padding=4,fontsize=8)
ax.set_xticks(range(5),labels);ax.set_yticks([0,.5,1,1.5,2],['0','0,5','1','1,5','2']);ax.set_ylim(0,2.38)
ax.legend(frameon=False,loc='upper right',ncol=2,fontsize=9)
bx.set_title('Сеть J. Полный цикл возврата',loc='left',pad=17,weight='bold',fontsize=12)
y=[100*float(a['cycle']) for a in rows('cycle') if a['policy']=='J_open']
for i in [0,1]:
    bars=bx.bar(np.arange(3)+.21*(2*i-1),y[3*i:3*i+3],.38,color=colors[i])
    bx.bar_label(bars,labels=[('%.1f'%v).replace('.',',')+'%' for v in y[3*i:3*i+3]],padding=4,fontsize=9)
bx.axhline(60,color='#283859',linestyle='--',linewidth=1)
bx.set_xticks([-.21,.21,.79,1.21,1.79,2.21],['24','32','56','64','88','96'])
bx.set_yticks([0,20,40,60,80,100],['0','20%','40%','60%','80%','100%'])
bx.set_ylim(0,104)
fig.text(.067,.063,'8 192 общих эпизода на условие. Вес постоянного шума 80%.\nD15 — все три прежние сети с нулевой наградой.',fontsize=9.5)
fig.text(.575,.063,'По горизонтали — шаг восстановления. Пунктир — порог\n60% для каждого из трёх исходных сроков.',fontsize=9.5)
fig.savefig('results/transfer.png',dpi=180)
