"""Average initial predictions and decisions from the two fixed runs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
from pathlib import Path

root = Path(__file__).resolve().parents[1]
navy,teal,coral,grey = '#162f48','#007969','#bf452e','#53687a'
plt.rcParams.update({'text.color':navy,'xtick.color':grey,'ytick.color':grey,'font.size':11,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#c3d0d5','axes.titleweight':'bold','axes.titlecolor':navy})
fig,axs = plt.subplots(1,2,figsize=(12,6.1),sharey=True)
fig.subplots_adjust(left=.075,bottom=.22,right=.965,top=.70,wspace=.12)
fig.text(.04,.91,'№ 50    Как запись пустого журнала меняет прогноз',fontsize=19,weight='bold')
fig.text(.04,.84,'Среднее по 13 основным линиям. Истинная средняя надёжность равна 50% при любом коде.',color=grey,fontsize=12)
for ax,folder,title in zip(axs,[root,root/'A'],['№ 50  ·  шаг 0,007','№ 50А  ·  шаг 0,04']):
    data = pd.read_csv(folder/'results/empty.csv.gz').query("panel=='main16'")
    ax.axhspan(48,52,color='#e5f4f1')
    for threshold in (48,52,56.8):
        ax.axhline(threshold,color='#8199a4',ls='--',lw=1.)
    ax.set_title(title,loc='left',pad=10)
    for tag,c,lab in [('original',grey,'До изменения'),('selected',coral,'Исходы только после применения'),
                      ('delayed',teal,'Все исходы')]:
        y = data[data.arm==tag].groupby('code').pred.mean()
        ax.plot(y.index,100*y,color=c,label=lab,lw=2.8)
    ax.set_xlim(0,1)
    ax.set_ylim(39.2,60.8)
    ax.set_yticks([40,44,48,50,52,56.8,60],['40%','44%','48%','50%','52%','56,8%','60%'])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
    ax.tick_params(length=0,pad=7)
    ax.set_xlabel('Код при нуле попыток',color=navy,labelpad=9)
    ax.grid(axis='x',color='#e0e9ed',alpha=.6)
    ax.set_axisbelow(True)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.03,.82),
           frameon=False,ncol=3,fontsize=11)
fig.text(.04,.055,'Пунктиром отмечены исходный порог окупаемости 56,8% и два новых порога. Внутри цветной полосы от 48% до 52%\nагент верно решает задачу при обеих новых ценах. Зачёт рассчитан отдельно по каждой линии.',color=grey,fontsize=10.4)
fig.savefig(root/'results/representation.png',dpi=165)
