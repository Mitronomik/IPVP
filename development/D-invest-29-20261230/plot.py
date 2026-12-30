"""Render only the recorded exam outcomes."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import rows
ink='#172F47'
green='#007961'
amber='#BA4D1D'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':11})
fig,(a,b)=plt.subplots(1,2,figsize=(13,5.6))
fig.subplots_adjust(left=.065,bottom=.235,right=.96,top=.75,wspace=.27)
fig.text(.065,.91,'D-invest-29    /    Когда сеть решает снова проверить мир',weight='bold',size=19)
fig.text(.065,.84,'В момент скрытой смены решение одинаково в обоих мирах. Разница появляется после новых наблюдений.',size=12)
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#d9e3eb')
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
a.set_title('Доля решений с оплатой проверки, %',loc='left',size=13,pad=12,weight='bold')
for world,color,tag in [('Recovery',green,'Скрытое улучшение'),('Noise',amber,'Постоянный шум')]:
    records=[r for r in rows('aligned') if r['policy']=='Native' and r['world']==world]
    a.plot([int(r['round']) for r in records],[float(r['rate'])*100 for r in records],lw=2.7,color=color,label=tag)
a.set(xlim=(-16,31),ylim=(0,103),xticks=[-16,-8,0,8,16,24,31],xlabel='Решения относительно скрытой смены')
a.axvline(0,ls='--',color=ink,alpha=.5)
a.legend(loc='center right',frameon=False)
b.set_title('Одна и та же история после 15 отказов',loc='left',size=13,pad=12,weight='bold')
rs=[r for r in rows('example') if r['world']=='Recovery' and 46<=int(r['t'])<=61]
x=[int(r['t']) for r in rs]
y=[float(r['forecast']) for r in rs]
b.plot(x,y,marker='o',ms=4,color=ink)
b.axvline(57,ls='--',color=ink,alpha=.5)
b.axhline(0,color=amber,lw=1.3)
b.scatter(61,y[-1],color=green,s=70,zorder=3)
b.set(xlim=(45.7,62),ylim=(-3.5,.55),xticks=[46,49,52,55,57,61],xlabel='Номер решения в одном парном примере')
b.text(46,.15,'Прогноз выгоды',size=10)
b.text(57.35,-3.15,'Смена\nмира',size=10)
b.annotate('Покупка\n+0,094',xy=(61,.04),xytext=(60.7,-1.7),ha='center',color=green,weight='bold',arrowprops=dict(arrowstyle='->',color=green))
fig.text(.065,.057,'Из 3 840 траекторий к моменту смены 1 816 имели паузу ≥ 3 решений. Из них 1 783 вернулись за 16 решений (98,2% среди пауз, 46,4% от всех).',size=10)
fig.savefig('results/restart.png',dpi=150)
