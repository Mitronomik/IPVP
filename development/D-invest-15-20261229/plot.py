from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','text.color':'#162741',
                     'xtick.color':'#40516a','ytick.color':'#40516a'})
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.3))
fig.subplots_adjust(left=.06,right=.97,top=.75,bottom=.22,wspace=.22)
fig.text(.06,.91,'D-invest-15    /    Когда осторожность блокирует поиск',fontsize=18,weight='bold')
for a in [ax,bx]:
    a.set_axisbelow(True);a.grid(axis='y',color='#dfe6ec')
    a.tick_params(length=0,pad=6);a.set_yticks(range(0,101,25),[str(i)+'%' for i in range(0,101,25)])
    a.set_ylim(-2,104)
ax.set_title('Варианты без покупок при обучении',loc='left',pad=16,weight='bold',fontsize=12)
colors=['#ba4c2b','#197968','#464e95']
for s,c in zip(B,colors):
    a=[int(r['empty']) for r in rows('training') if int(r['seed'])==s]
    ax.plot(range(1,49),np.array(a)*100/64,lw=2.1,color=c,label=str(s))
ax.legend(ncol=3,loc='center right',frameon=False)
ax.set_xticks([1,8,16,24,32,40,48]);ax.set_xlim(1,48)
bx.set_title('Доля покупок при восстановлении с шага 56',loc='left',pad=16,weight='bold',fontsize=12)
bx.axvspan(56,128,color='#e7edf4',zorder=-2)
bx.axvline(56,color='#8f9db5',ls='--',linewidth=1)
for k,label,color in [('likelihood','Накопление свидетельств','#197968'),('A277_N','Прежний модуль 277','#ba4c2b'),('B317_open','Новые сети','#464e95')]:
    a=np.unpackbits(read('trace_'+k)['buy'][2],axis=1).reshape(2048,16,8).mean((0,2))
    bx.stairs(100*a,np.arange(0,129,8),baseline=None,color=color,linewidth=2,linestyle='--' if k.startswith('B') else '-',label=label)
bx.legend(loc='center left',frameon=False,fontsize=9)
bx.set_xticks([0,24,56,88,127]);bx.set_xlim(0,128)
fig.text(.06,.065,'По 64 варианта в поколении. Все восемь лучших\nв каждом поколении отказались от всех проверок.',fontsize=10)
fig.text(.56,.065,'Средние по 8 раундам, 2 048 эпизодов. Линии сетей\nпочти совпадают. Серый фон — источник снова полезен.',fontsize=10)
fig.savefig('results/avoidance.png',dpi=180)
