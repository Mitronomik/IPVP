"""One panel for the fixed-background comparison, one for B33C on new test draws."""
from pathlib import Path
import csv,sys
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results'
def rows(prefix):
    with (out/(prefix+'summary.csv')).open() as f:
        return {r['metric']:float(r['mean'])*100 for r in csv.DictReader(f) if r['group']=='16'}
base=rows('')
adapt=rows('adapt_')
f=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="670" viewBox="0 0 1160 670">',
   '<title>Принятие модели при фиксированном фоне и перенос после дополнительного обучения</title>',
   '<rect width="1160" height="670" fill="#f7f8f6"/>']
ink='#17344a'
green='#00776a'
orange='#b45028'
muted='#49677b'
def label(x,y,s,size=18,color=ink,weight=400,anchor='start'):
    f.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans,sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}">{s}</text>')
def line(x,y,x1,y1,color,width=1):
    f.append(f'<path d="M{x} {y} L{x1} {y1}" stroke="{color}" stroke-width="{width}"/>')
num=lambda x:f'{x:.2f}'.replace('.',',')+'%'
label(40,42,'ИПВП   /   33 + 33C      •      13 систем   /   512 повторов на режим и систему',16,green,700)
label(40,91,'Как уровень успеха влияет на доверие к открытию',32,ink,700)
line(558,132,558,549,'#d0dbdf')
label(40,160,'Как часто принята замена',23,ink,700)
label(40,192,'При успехе привычного действия в 50% случаев',16,muted)
for i,(k,t) in enumerate(zip('NTWH',('Шум','Временный эффект','Слабый устойчивый эффект','Поздний эффект'))):
    y=238+i*78
    label(40,y,t,17,ink,600)
    for j,(name,color) in enumerate([('old',orange),('new',green)]):
        a=base[name+'_'+k]
        y0=y+16+j*18
        line(40,y0,405,y0,'#e1e8e9',9)
        line(40,y0,40+a*3.65,y0,color,9)
        label(513,y0+5,num(a),16,color,700,'end')
label(602,160,'Перенос на другой уровень успеха',23,ink,700)
label(602,192,'Сбалансированная точность различения шума',16,muted)
label(602,214,'и слабого устойчивого эффекта в новых испытаниях',16,muted)
Y=lambda a:506-(a-40)*4.3
X=lambda i:670+104*i
for v in [40,50,60,70,80,90,100]:
    line(662,Y(v),1096,Y(v),'#bacbd0' if v==50 else '#dce4e5')
    label(650,Y(v)+6,str(v)+'%',15,muted,anchor='end')
for j,v in enumerate([42,46,50,54,58]):
    label(X(j),532,str(v)+'%',16,muted,anchor='middle')
for name,color in [('before',orange),('varied',green)]:
    points=[(X(j),Y(adapt[f'{name}_{v}_balanced'])) for j,v in enumerate([42,46,50,54,58])]
    for a,b in zip(points,points[1:]): line(*a,*b,color,3)
    for x,y in points: f.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
for x,a,b in [(40,'Прежний критерий','Обновлённый критерий'),(602,'После опыта 33','После смены фона в практике')]:
    for x0,t,color in [(x,a,orange),(x+209,b,green)]:
        line(x0,571,x0+18,571,color,5)
        label(x0+26,576,t,15,color,600)
line(40,603,1120,603,'#cbd8db')
label(40,638,'Справа по горизонтали – успех привычного действия. В практике 33C он менялся от 47% до 53%.',18,muted)
(out/'trust.svg').write_text('\n'.join(f+['</svg>','']))
