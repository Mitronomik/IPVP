"""Measured code semantics and training stability. No reconstructed predictions."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import json

out = Path(__file__).resolve().parents[1]/'results'
audit = json.loads((out/'closure.json').read_text())
d = pd.read_csv(out/'selection.csv')
passes = d.assign(ok=d.hits==d.n).groupby('k').ok.sum()
ink,sub,teal,blue,pale = '#17364A','#486275','#007565','#3559AD','#E6EFF4'
fig = plt.figure(figsize=(12,5.75),facecolor='white')
fig.text(.05,.902,'Четыре кода описывают эффект любой истории',color=ink,size=20,weight='bold')
fig.text(.05,.833,'У каждой ячейки две возможные начальные версии. По двум ответам можно узнать смысл кода.',
         size=12,color=sub)
a = fig.add_axes([.05,.23,.47,.52])
a.set(xlim=(0,1),ylim=(0,1))
a.axis('off')
a.text(0,.92,'Как сеть 640 закодировала фрагменты',size=13,color=ink,weight='bold')
for x,s in [(.05,'Код'),(.31,'Из A'),(.53,'Из B'),(.69,'Действие')]:
    a.text(x,.77,s,ha='left' if x>.6 else 'center',size=10,color=sub)
names = {(0,1):'Сохранить',(1,0):'Переключить',(0,0):'Установить A',(1,1):'Установить B'}
for i,row in enumerate(audit[0]['decoding']):
    y = .616-.163*i
    a.axhline(y+.091,color=pale,lw=1)
    a.text(.05,y,str(i),ha='center',va='center',color=ink,size=12,weight='bold')
    for x,v in zip([.31,.53],row):
        a.text(x,y,'AB'[v],ha='center',va='center',weight='bold',size=12,color=[teal,blue][v])
    a.text(.69,y,names[tuple(row)],size=11,color=ink,va='center')
b = fig.add_axes([.57,.23,.38,.52])
b.axis('off')
b.set(xlim=(0,1),ylim=(0,1))
b.text(.0,.92,'Сколько моделей прошли проверку',size=13,color=ink,weight='bold')
b.text(.0,.77,'Без ошибок на 4 096 проверочных историях',size=10,color=sub)
for j,(k,v) in enumerate(passes.items()):
    y = .64-.127*j
    color = teal if k==4 else blue
    b.text(0,y,str(k)+' кода' if k<5 else str(k)+' кодов',size=10.5,va='center',color=ink)
    b.barh(y,.58,left=.22,height=.065,color=pale)
    b.barh(y,.58*v/15,left=.22,height=.065,color=color)
    b.text(.99,y,str(v)+' из 15',size=10.5,ha='right',va='center',color=color,weight='bold')
fig.text(.05,.126,'Во всех пяти сериях выбран минимальный безошибочный словарь из четырёх кодов.',
         size=12,weight='bold',color=teal)
fig.text(.05,.063,'Три ячейки занимают 6 бит. Запись хранится в одном байте. Номера кодов у разных моделей могут отличаться.',
         color=sub,size=10.5)
fig.savefig(out/'composition.png',dpi=150)
