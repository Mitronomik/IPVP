"""One panel per experimental question. Only main lines, equal line weights."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
import numpy as np

out = Path(__file__).resolve().parents[1]/'results'
main = pd.read_csv(out/'lines.csv').query("panel=='main16'").mean(numeric_only=True)
partial = pd.read_csv(out/'partial.csv').query("panel=='main16'").groupby('n').mean(numeric_only=True)
navy,green,orange,grey = '#193246','#00796b','#b74227','#506777'
plt.rcParams.update({'text.color':navy,'xtick.color':grey,'ytick.color':grey,'font.size':10.5,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#c3d0d5','axes.titleweight':'bold','axes.titlecolor':navy})
fig,(ax,bx) = plt.subplots(1,2,figsize=(12,6.1),width_ratios=[.85,1.15])
fig.subplots_adjust(left=.165,bottom=.245,right=.965,top=.715,wspace=.31)
fig.text(.04,.91,'№ 51    Когда стоит перепроверять отказ?',fontsize=19,weight='bold')
fig.text(.04,.84,'Средние по 13 основным линиям. Цена всех купленных проб вычтена из выигрыша.',fontsize=12,color=grey)
ax.set_title('№ 51   Исходы отказов скрыты',loc='left',pad=14)
names = ['Сеть','Простое правило','Из расхождений','Из отказов','Любой участок','Подмена ответов']
x = main[['net','rule','dispute','refusal','uniform','swap']].to_numpy()
ax.barh(np.arange(len(x)),x,color=[green,navy,'#829bac','#829bac','#829bac',orange],height=.62)
ax.set_yticks(range(len(x)),names)
ax.set_xlim(-.155,.37)
ax.set_xticks([])
ax.invert_yaxis()
ax.axvline(0,color=grey,lw=.8)
for i,v in enumerate(x):
    ax.text(max(0,v)+.01,i,f'{v:.3f}'.replace('.',','),va='center',weight='bold')
ax.set_xlabel('Выигрыш к сохранению исправления',color=navy,labelpad=9)
bx.set_title('№ 51А   Видна часть исходов',loc='left',pad=14)
pos = np.arange(len(partial))
bx.axhline(0,color=grey,lw=.8)
bx.bar(pos,partial.gain,color=[green if x>0 else orange for x in partial.gain],width=.53,label='Сеть')
bx.plot(pos,partial.optimal_gain,color=navy,marker='o',label='Оптимум',lw=1.5)
bx.set_ylim(-.034,.137)
bx.set_xticks(pos,partial.index)
bx.set_yticks([-.03,0,.03,.06,.09,.12])
bx.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
bx.set_axisbelow(True)
bx.grid(axis='y',color='#e0e9ed')
bx.legend(frameon=False,loc='upper right')
bx.set_xlabel('Число уже известных исходов на участке',color=navy,labelpad=9)
for a in (ax,bx):
    a.tick_params(length=0,pad=6)
fig.text(.04,.066,'Сеть и простое правило выбрали одни и те же два\nучастка. Ответы другого прибора привели к убытку.',color=grey,fontsize=10.4)
fig.text(.53,.066,'Здесь измерен прирост к решению без новых проб.\nПри 24, 32 и 48 исходах пробы в среднем убыточны.',color=grey,fontsize=10.4)
fig.savefig(out/'refusals.png',dpi=165)
