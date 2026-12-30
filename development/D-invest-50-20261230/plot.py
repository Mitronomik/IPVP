"""Plot a disclosed example and held-out comparisons."""
from core import rows
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#102f48';muted='#465f75';teal='#007c71';red='#b7421d';line='#d6e0e6'
ex=json.load(open('results/example.json'))
fig=plt.figure(figsize=(12,7.8))
def label(x,y,s,size=11,c=muted,b='normal'):
    fig.text(x,y,s,fontsize=size,color=c,weight=b,ha='left',va='center')
label(.04,.944,'D-invest-50    /    Два разных опыта, один и тот же выбор',19,ink,'bold')
label(.04,.88,'Пример Rel 37. Первые четыре результата поддерживают разные действия. Затем следуют шесть одинаковых успехов.',11)
label(.04,.792,'Действие',11,ink,'bold')
for i,c in enumerate(ex['operations']):
    x=.17+.045*i
    label(x,.792,c,12,ink,'bold')
    for j,d in enumerate(ex['history']):
        hit=d['payoffs'][i]=='+'
        label(x,.725-j*.07,'+' if hit else '−',16,teal if hit else red,'bold')
label(.04,.725,'История 1');label(.04,.655,'История 2')
for x in [.331,.608]:
    fig.add_artist(plt.Line2D([x,x],[.618,.82],transform=fig.transFigure,lw=1,color=line))
label(.65,.792,'Опыт за',11,ink,'bold');label(.775,.792,'Советы',11,ink,'bold');label(.905,.792,'Выбор',11,ink,'bold')
for i in [0,1]:
    y=.725-.07*i
    label(.65,y,['F   15,5 к 1','I    241,7 к 1'][i],11,ink)
    label(.785,y,'I  /  F',12,muted)
    label(.922,y,'F',13,teal if not i else red,'bold')
label(.04,.565,'F — следовать указателю, I — инвертировать. В обеих историях порядок показа советов не повлиял на ответ.',10)
label(.04,.467,'Точность выбора адреса за 12 решений в двух стабильных мирах',15,ink,'bold')
D=rows('summary')
for j,a in enumerate(('Slot','Rel')):
    ax=fig.add_axes([.337+.327*j,.126,.288,.256])
    ax.set_title(a,loc='left',fontweight='bold',color=ink)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8,colors=muted)
    ax.set_axisbelow(True);ax.grid(axis='x',color=line)
    ax.set_xlim(50,84);ax.set_ylim(-.5,3.5)
    ax.set_xticks([50,60,70,80],['50%','60%','70%','80%'])
    ax.set_yticks([3,2,1,0],['Прямой доступ к памяти','Обучение без прямого доступа','Отключение после обучения','Правило по последней награде'] if j==0 else [])
    for y,p,c in zip([3,2,1,0],'XMUW',[teal,ink,muted,'#99602a']):
        v=100*float(next(r['stable'] for r in D if r['arm']==a and r['policy']==p))
        ax.barh(y,v-50,left=50,height=.49,color=c)
        ax.text(v+.5,y,f'{v:.2f}%'.replace('.',','),color=c,va='center',weight='bold',size=10)
label(.04,.036,'У обоих советчиков память сохранена. Доступ меняется только у переключателя. Средние по пяти сетям в каждой группе.',10)
fig.savefig('results/overview.png',dpi=150)
