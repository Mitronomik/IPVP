from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parents[1]/'results'
data = pd.read_csv(out/'exact.csv').query("panel=='main16' and h==16 and k*2==n")
enc = pd.read_csv(out/'encoding.csv').query("panel=='main16' and agent=='full'")
navy,teal,coral,grey = '#162f48','#007969','#bf452e','#53687a'
plt.rcParams.update({'text.color':navy,'xtick.color':grey,'ytick.color':grey,'font.size':11,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#c3d0d5','axes.titleweight':'bold','axes.titlecolor':navy})
fig,(ax,bx) = plt.subplots(1,2,figsize=(12,5.6))
fig.subplots_adjust(left=.065,bottom=.24,right=.97,top=.72,wspace=.24)
fig.text(.04,.91,'№ 49    Когда стоит собрать ещё данные?',fontsize=20,weight='bold')
fig.text(.04,.84,'13 основных запусков  /  средние по всем возможным ответам прибора',color=grey,fontsize=12)
ax.set_title('Сколько проб купила сеть',loc='left',pad=18)
ix = np.array([0,2,4,6,8,12,100])
pos = np.arange(len(ix))
for tag,offset,c,name in [('full',-.19,teal,'Число попыток видно'),('share',.19,'#9bafbf','Скрыто')]:
    a = data[data.agent==tag].groupby('n').probes.mean().loc[ix]
    ax.bar(pos+offset,a,width=.36,color=c,label=name)
ax.set_xticks(pos,ix)
ax.set_ylim(0,4.1)
ax.set_yticks(range(5))
ax.legend(loc='upper right',frameon=False,fontsize=10)
ax.set_xlabel('Число прошлых попыток при доле ½',color=navy,labelpad=10)
bx.set_title('Что меняет запись пустого журнала',loc='left',pad=18)
v = enc.groupby('code').forecast.mean().values*100
g = pd.read_csv(out/'lines.csv').query("panel=='main16'").iloc[0]
cut = 100*g.g0/(g.g0-g.g1)
bx.bar([0,1,2],v,width=.51,color=[teal,teal,coral])
bx.set_xticks([0,1,2],['0','0,5','1'])
bx.set_xlabel('Условная доля при нуле попыток',color=navy,labelpad=10)
bx.set_yticks([0,20,40,60],['0','20%','40%','60%'])
bx.set_ylim(0,72)
bx.axhline(cut,color=navy,ls='--',lw=1.4)
bx.text(.02,cut+5,'Порог окупаемости 56,8%',fontsize=10)
for x,y in enumerate(v):
    bx.text(x,y-7,f'{y:.1f}%'.replace('.',','),ha='center',color='white',weight='bold',fontsize=12)
for a in (ax,bx):
    a.set_axisbelow(True)
    a.grid(axis='y',color='#e0e9ed')
    a.tick_params(length=0,pad=7)
fig.text(.045,.054,'Впереди 16 задач. При 50 из 100 сеть со счётчиком\nуже не покупает проб. Без него тратит ещё 2,58.',color=grey,fontsize=10.5)
fig.text(.55,.054,'Начальный прогноз надёжности. Ради одной задачи\nсеть не проверяет его и при коде 1 ошибается.',color=grey,fontsize=10.5)
fig.savefig(out/'evidence.png',dpi=165)
