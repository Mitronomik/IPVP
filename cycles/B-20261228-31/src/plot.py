"""Model-assigned classes in the evaluator's hidden coordinate system, and cohort metrics."""
from pathlib import Path
import numpy as np
from xml.sax.saxutils import escape
import sys,csv
from cohort import ROWS,path,read,parent
from run31 import simulate,D

dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results'
with (dest/'summary.csv').open() as f:
    stats={r['metric']:float(r['mean']) for r in csv.DictReader(f) if r['group']=='16'}
i=next(i for i,row in enumerate(ROWS) if row['group']=='main' and row['origin']=='16')
r=ROWS[i]
_,data=read(path(r))
channel,model,*_=parent(i)
ink,gray,green,rust,blue,light='#152f40','#465f71','#00786d','#c54c2f','#275c9f','#dae2df'
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="864" viewBox="0 0 1160 864">',
     '<rect width="1160" height="864" fill="#fcfbf7"/>','<g font-family="DejaVu Sans,sans-serif">']
def txt(x,y,s,size=16,c=ink,w=400,a='start'):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{w}" text-anchor="{a}">{escape(s)}</text>')
def line(x,y,end,v,c=light,width=1):
    out.append(f'<path d="M{x} {y} L{end} {v}" stroke="{c}" stroke-width="{width}"/>')
def dot(x,y,c,size):
    out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{size}" fill="{c}" opacity=".79"/>')
def pct(v): return f'{100*v:.2f}%'.replace('.',',')

txt(44,40,'ИПВП   /   ЦИКЛ 31     •     КАК СЕТЬ РАЗДЕЛИЛА НАБЛЮДЕНИЯ',15,green,700)
txt(44,88,'Одинаковые ошибки, разные закономерности',35,ink,700)
txt(44,127,'Один и тот же журнал успехов и неудач. Сеть видит шесть дополнительных показаний в каждой сцене.',18,gray)
dot(51,172,green,6)
txt(67,178,'Прежнее действие обычно успешно',17,ink)
dot(466,172,rust,6)
txt(482,178,'Обычно ошибочно',17,ink)
txt(1115,178,'Цвет задан пробной классификацией',15,gray,400,'end')
for j,(k,title,label) in enumerate([('L','Один скрытый сигнал','Важна сторона от вертикали'),
                                     ('P','Связь двух сигналов','Важна пара знаков'),
                                     ('X','Случайные исходы','Устойчивого разделения нет')]):
    x=44+j*370
    txt(x,235,title,20,ink,700)
    txt(x,264,label,16,gray)
    out.append(f'<rect x="{x}" y="285" width="330" height="296" fill="#f0f3f1" rx="6"/>')
    line(x,433,x+330,433,'#9bacae')
    line(x+165,285,x+165,581,'#9bacae')
    n=int(np.flatnonzero((data['exam_mode']==j)&(data['exam_rep']==0))[0])
    u,*_=simulate(r['seed'],0,False,k,channel,model)
    axes=u[D:,-6:]@data['exam_rotation'][n].T
    groups=data['exam_group'][n,D:]
    problem=data['exam_rates'][n,groups]<.5
    for (a,b),bad in zip(axes[:480,:2],problem[:480]):
        assert abs(a)<4.5 and abs(b)<4.5
        dot(x+165+35*a,433-32*b,rust if bad else green,2.9)
txt(44,618,'Первые 480 новых сцен системы '+str(r['seed'])+', повтор 0. Оси восстановлены после испытания и скрыты от сети.',16,gray)
line(44,644,1115,644,ink)
txt(44,682,'Доля верных действий в основной группе из 13 систем',21,ink,700)
for j,(k,label) in enumerate([('L','Один сигнал'),('P','Два сигнала'),('X','Случайность')]):
    x=44+370*j
    txt(x,724,label,16,gray,700)
    txt(x,770,pct(stats[k+'_old']),29,gray,700)
    txt(x+140,770,'→',29,gray)
    txt(x+191,770,pct(stats[k+'_actual']),29,green if j<2 else ink,700)
    txt(x,801,'Прежняя модель',15,gray)
    txt(x+191,801,'Решение агента',15,gray)
txt(44,841,'При случайных исходах 50% – предел ожидаемой точности по доступным данным.',16,gray)
out.append('</g></svg>')
(dest/'classes.svg').write_text('\n'.join(out)+'\n')
