"""Descriptive plot, fixed D13 loss case."""
import numpy as np
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','text.color':'#162741',
                     'xtick.color':'#40516a','ytick.color':'#40516a'})
fig,axs=plt.subplots(1,2,figsize=(12,5.25),gridspec_kw={'width_ratios':[1.18,1]})
fig.subplots_adjust(left=.06,right=.95,top=.75,bottom=.22,wspace=.31)
fig.text(.06,.91,'D-invest-14    /    Как сеть 293 меняла срок проверки',fontsize=18,weight='bold')
ax,bx=axs
for a in axs:
    a.set_axisbelow(True);a.grid(axis='y',color='#e1e7ec')
    a.tick_params(length=0,pad=6)
ax.set_title('Доля решений оставить исходный срок',loc='left',pad=17,weight='bold',fontsize=12)
colors=['#1b7569','#b65b34','#596794']
for (key,label),col in zip([('E','Полезно сразу'),('L','Полезно позже'),('N','Всегда шум')],colors):
    with np.load(f'raw/net293_{key}.npz') as z:
        a=z['act']
    y=(a==0).reshape(64,-1,8).mean((0,2))
    ax.step(np.arange(0,513,8),100*np.r_[y,y[-1]],where='post',linewidth=2,color=col,label=label)
ax.axvspan(384,512,color='#e7edf4',zorder=-2)
ax.axvline(384,color='#8f9db5',ls='--',linewidth=1)
ax.text(448,53,'Экзамен',ha='center',fontsize=10,color='#344962')
ax.set_yticks(range(0,101,25),[str(i)+'%' for i in range(0,101,25)])
ax.set_xlim(0,512);ax.set_xticks([0,96,192,288,384,512]);ax.set_ylim(-3,105)
ax.legend(frameon=False,loc='center',bbox_to_anchor=(.47,.53),fontsize=10)
bx.set_title('Средний выигрыш в мире D13',loc='left',pad=17,weight='bold',fontsize=12)
with open('results/performance.csv') as f:
    data={z['policy']:z for z in csv.DictReader(f) if z['seed']=='293' and z['world']=='D13'}
for i,key in enumerate(['original','net','table','later']):
    y=float(data[key]['mean']);l=float(data[key]['low']);u=float(data[key]['high'])
    bx.bar(i,y,color=['#b65b34','#1b7569','#596794','#596794'][i],width=.61)
    bx.errorbar([i],y,yerr=[[y-l],[u-y]],fmt='none',ecolor='#172537',capsize=4,lw=1)
    bx.text(i,(u+.004 if y>0 else l-.007),('{:+.4f}'.format(y)).replace('.',','),ha='center',weight='bold')
bx.set_xticks(range(4),['Исходный\nсрок','Сеть','Таблица','Всегда\n+24'])
bx.set_yticks([-.04,-.02,0,.02,.04,.06],['−0,04','−0,02','0','0,02','0,04','0,06'])
bx.set_ylim(-.046,.071);bx.axhline(0,color='#27394b',linewidth=1)
fig.text(.06,.072,'Каждые 8 решений усреднены по 64 повторам. На экзамене\nслучайная разведка и обновление весов отключены.',fontsize=10)
fig.text(.55,.072,'На один план. Отрезки показывают ±1,96 стандартной\nошибки по повторам при фиксированных пулах.',fontsize=10)
fig.savefig('results/strategy.png',dpi=180)
