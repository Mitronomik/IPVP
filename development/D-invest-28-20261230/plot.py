from model import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
ink='#162e40';teal='#007765';red='#b14126';blue='#3066a2';muted='#465e70'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False})
q=rows('trajectory');t=np.arange(1,25)
def series(name):return np.array([float(r['quota']) for r in q if r['world']==name and r['policy']=='Native'])
fig=plt.figure(figsize=(14,7),dpi=150,facecolor='#f9faf8')
fig.text(.045,.92,'D-invest-28    /    Когда сети удаётся изменить бюджет',weight='bold',size=20)
fig.text(.045,.862,'Среднее число проверок из восьми доступных мест. При смене режима память сохраняется.',color=muted,size=12)
fig.text(.045,.77,'Без изменения режима',weight='bold',size=14)
fig.text(.528,.77,'Скрытая смена после 12-го решения',weight='bold',size=14)
for i in range(2):
    ax=fig.add_axes([.065+.485*i,.277,.405,.438])
    ax.set_facecolor('#f9faf8');ax.grid(axis='y',color='#dce6e8');ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=7);ax.set_xticks([1,4,8,12,16,20,24]);ax.set_ylim(-.13,5.25)
    ax.set_xlim(.8,24.3);ax.set_xlabel('Номер решения',labelpad=9)
    if i==0:
        for mode,name,color in [('stable','Устойчивый',teal),('moving','Изменчивый',blue),('noise','Непредсказуемый',red)]:
            ax.plot(t,series(mode),lw=2.6,c=color,label=name,marker='o',ms=3.5)
        ax.legend(loc='center right',frameon=False)
    else:
        ax.axvspan(12.5,24.3,color='#eaf0ef')
        ax.axvline(12.5,c='#69818a',lw=1,ls='--')
        ax.plot(t,series('stable_to_noise'),c=teal,marker='o',ms=3.5,lw=2.6)
        ax.plot(t,series('noise_to_stable'),c=red,marker='o',ms=3.5,lw=2.6)
        ax.text(15,4.0,'Устойчивый →\nнепредсказуемый',color=teal,weight='bold')
        ax.text(3.0,2.1,'Непредсказуемый →\nустойчивый',color=red,weight='bold')
        ax.text(19,.48,'0,016',color=red,weight='bold')
        ax.annotate('',xy=(22,.035),xytext=(21,.45),arrowprops=dict(arrowstyle='->',color=red))
fig.text(.045,.118,'99,3% траекторий',weight='bold',size=17,color=red)
fig.text(.25,.122,'без единой новой проверки после перехода от непредсказуемого мира к устойчивому.',size=12)
fig.text(.045,.058,'1 907 из 1 920 траекторий. Пять сетей на общих лентах. Подпись 0,016 — среднее за последние четыре решения.',size=10,color=muted)
fig.savefig('results/volatility.png')
