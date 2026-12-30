"""Visual summary of actual route choices and the two archived paired tests."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from train65 import STORE,read,sub

out = Path(__file__).resolve().parents[1]/'results'
a = pd.read_csv(out/'adaptation.csv')
s = pd.read_csv(out/'summary.csv')
paired = s.loc[s.law==s.group]
labels = [('same','Задача прежняя'),('invert','Ответы поменялись местами'),
          ('first','Важна первая команда'),('last','Важна последняя команда'),('noise','Случайный ответ')]
routes = ['keep','read','extend']
a['no_cost'] = a[['keep_p','read_p','extend_p']].idxmax(axis=1).str.removesuffix('_p')
a[['run','law','choice','no_cost','sham']].to_csv(out/'price_control.csv',index=False)
_,d = read(STORE/'choices_39100000.zip')
before = sub(d,'first_pre')['byte'][:2,0]
after = sub(d,'first_first_650_pre')['aux'][:2,0]
fig = plt.figure(figsize=(12.7,6.6),facecolor='white')
dark,grey,teal,blue,rust = '#143348','#4C6276','#007461','#355BA6','#9F461B'
fig.text(.045,.908,'Когда сеть меняет способ хранения опыта',size=21,weight='bold',color=dark)
fig.text(.045,.843,'Пять запусков для каждого условия. Старый байт сохраняется для исходного вопроса.',size=12,color=grey)
ax = fig.add_axes([.045,.252,.545,.50])
ax.axis('off')
ax.set(xlim=(0,1),ylim=(0,1))
for j,t in enumerate(['Без изменений','Новое чтение','Второй байт']):
    ax.text(.455+j*.19,.945,t,ha='center',color=grey,size=10)
for i,(k,title) in enumerate(labels):
    y = .816-i*.175
    ax.text(0,y,title,size=11,va='center',color=dark)
    for j,key in enumerate(routes):
        n = int(((a.law==k)&(a.choice==key)).sum())
        c = [grey,blue,teal][j]
        x = .455+j*.19
        ax.add_patch(plt.Rectangle((x-.086,y-.069),.172,.138,color=c if n else '#EDF2F5',lw=0))
        ax.text(x,y,f'{n} из 5' if n else '0',size=11,ha='center',va='center',
                color='white' if n else grey,weight='bold' if n else 'normal')
ax2 = fig.add_axes([.607,.252,.35,.50])
ax2.axis('off')
ax2.set(xlim=(0,1),ylim=(0,1))
ax2.text(0,.945,'Точность на 5 120 парах',size=13,color=dark,weight='bold')
for i,(key,t,c) in enumerate([('read','Новое чтение старого байта',blue),('agent','Дополнительный байт',teal),
                              ('swap','Обмен вторыми байтами',rust)]):
    y = .80-i*.286
    v = paired[key].mean()
    ax2.text(0,y,t,va='center',color=dark,size=11)
    ax2.text(.99,y,f'{v:.0%}',ha='right',va='center',color=c,weight='bold',size=12)
    ax2.barh(y-.094,.99,height=.057,color='#E7EFF4')
    ax2.barh(y-.094,.99*v,height=.057,color=c)
fig.text(.045,.16,f'Одна пара из архива. В обоих случаях старый байт равен {before[0]}. Второй байт равен {after[0]} или {after[1]}.',
         size=12,weight='bold',color=teal)
fig.text(.045,.091,'Конечная версия одинакова, но первая команда была разной. После обмена дополнительными байтами оба ответа неверны.',
         size=10.5,color=grey)
fig.savefig(out/'repair.png',dpi=150)
