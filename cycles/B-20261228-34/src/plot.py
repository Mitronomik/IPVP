"""Plot the main-group summaries. Each point is aggregated over the 13 systems."""
from pathlib import Path
import csv,sys
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results'
def rows(prefix):
    with (out/(prefix+'summary.csv')).open() as f:
        return {r['metric']:float(r['mean'])*100 for r in csv.DictReader(f) if r['group']=='16'}
base=rows('')
scale=rows('scale_')
alloc=rows('allocation_')
stop=rows('stop_')
f=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="730" viewBox="0 0 1180 730">',
   '<title>Число полезных открытий при смене метода и объёма наблюдений</title>',
   '<rect width="1180" height="730" fill="#f7f8f6"/>']
ink='#17344a'
green='#00776a'
orange='#b45028'
muted='#49677b'
def label(x,y,s,size=18,color=ink,weight=400,anchor='start'):
    f.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans,sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}">{s}</text>')
def line(x,y,x1,y1,color,width=1):
    f.append(f'<path d="M{x} {y} L{x1} {y1}" stroke="{color}" stroke-width="{width}"/>')
num=lambda x:f'{x:.1f}'.replace('.',',')+'%'
label(40,42,'ИПВП   /   34–34C      •      13 систем   /   104 эпизода на каждое слабое правило',16,green,700)
label(40,90,'Когда дополнительный опыт помогает заметить сигнал',32,ink,700)
label(40,130,'При прежнем бюджете в 34 агент сменил метод с полезным результатом в '+str(round(base['weak_success']*208/100))+' случаях из 208.',19,muted)
line(595,168,595,582,'#cbd8db')
label(40,199,'34А   /   Общий журнал действий',22,ink,700)
label(40,233,'Полезные открытия при заданном объёме',17,muted)
Y=lambda a:502-a*2.32
X=lambda i:120+135*i
for v in [0,25,50,75,100]:
    line(107,Y(v),549,Y(v),'#d7e1e3')
    label(96,Y(v)+6,str(v)+'%',15,muted,anchor='end')
for j,v in enumerate(['6 144','24 576','98 304','196 608']):
    label(X(j),528,v,16,muted,anchor='middle')
for name,color in [('weakL',green),('weakP',orange)]:
    points=[(X(j),Y(scale[f'common{k}_{name}_success'])) for j,k in enumerate([1,4,16,32])]
    for a,b in zip(points,points[1:]): line(*a,*b,color,3)
    for j,(x,y) in enumerate(points):
        f.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
        if j>0 or name=='weakL':
            label(x-(16 if j in (1,2) else 0),y-17,num(scale[f'common{[1,4,16,32][j]}_{name}_success']),16,color,700,'middle')
for x,t,color in [(40,'Один признак L',green),(279,'Связь двух признаков P',orange)]:
    line(x,566,x+20,566,color,4)
    label(x+28,571,t,16,color,600)
label(629,199,'34B и 34C   /   Момент остановки',22,ink,700)
label(629,233,'Полезные открытия по двум правилам вместе',17,muted)
items=[('Случайное назначение объёмов',alloc['random_success']),
       ('Смесь двух соседних объёмов',alloc['adjacent_success']),
       ('Остановку выбирает сеть',alloc['learned_success']),
       ('Всегда 196 608 проб',(stop['fixed32_weakL_success']+stop['fixed32_weakP_success'])/2)]
for i,(t,z) in enumerate(items):
    y=277+i*77
    color=green if i==2 else muted
    label(629,y,t,17,ink,700 if i==2 else 400)
    line(629,y+23,1032,y+23,'#d7e1e3',12)
    line(629,y+23,629+4.03*z,y+23,color,12)
    label(1134,y+29,num(z),19,color,700,'end')
    if i==2: line(629,y+49,1134,y+49,'#b4c6cf')
label(629,571,'Первые три варианта в среднем тратят 132 096 проб.',16,muted)
line(40,610,1140,610,'#cbd8db')
label(40,645,'Засчитано применение метода, который повысил ожидаемый успех более чем на 2 процентных пункта.',17,ink)
label(40,677,'Слева способы сравниваются на отдельных испытаниях. Справа сеть оценивает параметры моделей',17,muted)
label(40,702,'по накопленным случайным действиям. В 34B и 34C шум учитывается отдельно от слабых правил.',17,muted)
(out/'sensitivity.svg').write_text('\n'.join(f+['</svg>','']))
