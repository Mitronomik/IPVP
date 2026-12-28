"""Reproducible figure. Each series averages 16 trained systems with equal weight."""
import csv, sys, statistics
from pathlib import Path
from html import escape
src=Path('results')
ink='#152f47';accent='#047768';neutral='#ac4f27';gray='#475d75'
def rows(path):
    with (src/path).open() as f:return list(csv.DictReader(f))

svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="846" viewBox="0 0 1280 846">',
     '<title>ИПВП, цикл 16. Что выбирали системы после отказа привычной проверки</title>',
     '<rect width="1280" height="846" fill="#fafbfc"/>',
     '<g font-family="DejaVu Sans, sans-serif">']
def txt(x,y,text,size=18,color=ink,bold=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{bold}" font-size="{size}" fill="{color}">{escape(text)}</text>')
def line(x,y,r,z,c,w=1,dash=''):
    svg.append(f'<path d="M{x} {y}L{r} {z}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
txt(54,48,'ИПВП    /    ЦИКЛ 16      •      28 ДЕКАБРЯ 2026',17,accent,700)
txt(54,100,'Что выбирала сеть, когда разворот перестал работать',36,ink,700)
txt(54,141,'Доля решений в каждой группе из 16 систем. Одно решение на 96 предметов, усреднение по 16 пакетам.',19,gray)
for x,col,label in [(55,ink,'Прежняя проверка'),(349,neutral,'Воздержаться'),(602,accent,'Новый опыт')]:
    line(x,184,x+34,184,col,5)
    txt(x+48,191,label,19,col,700)
line(871,170,871,198,gray,2,'4 4')
txt(888,191,'Скрытая поломка',19,gray)
for off,folder,title in [(0,'main/','Случайные пробы в 18% случаев'),(605,'free/main/','Без принудительных проб')]:
    txt(off+54,251,title,23,ink,700)
    sl=[r for r in rows(folder+'curves.csv') if r['arm']=='change' and int(r['end'])>=-80]
    steps=sorted({int(r['end']) for r in sl})
    def x(t):return off+117+(t+96)/1296*490
    def y(v):return 545-250*v
    for v in [0,.25,.5,.75,1]:
        line(x(-96),y(v),x(1200),y(v),'#d2dee6')
        txt(x(-96)-12,y(v)+6,str(int(v*100))+'%',16,gray,anchor='end')
    for t in (0,300,600,900,1200):txt(x(t),574,str(t),17,gray,anchor='middle')
    line(x(0),282,x(0),551,gray,2,'5 4')
    for metric,color in [('old',ink),('defer',neutral),('probe',accent)]:
        points=[]
        for step in steps:
            a=[float(r[metric]) for r in sl if int(r['end'])==step]
            assert len(a)==16
            val=statistics.mean(a)
            points += ['%.2f,%.2f'%(x(t),y(val)) for t in (step-16,step)]
        svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3.6" stroke-linejoin="round"/>')
    txt(x(552),607,'Пакеты после поломки',17,gray,anchor='middle')
    checks=rows(folder+'criteria.csv')
    n=sum(int(r['new_method']) for r in checks)
    passed=sum(int(r['all_pass']) for r in checks)
    txt(off+54,668,f'{n} из 16',33,accent,700)
    txt(off+242,667,'нашли работающий способ',20,ink)
    txt(off+54,719,f'{passed} из 16',33,ink,700)
    txt(off+242,718,'прошли все четыре проверки',20,ink)
line(54,753,1225,753,'#c7d7e2')
txt(54,790,'Показан выбор до случайных подмен. Справа новый прибор был доступен с начала эксперимента.',18,gray)
txt(54,820,'При отключении нового прибора каждая из 16 систем справа повторила все свои решения за 1 200 пакетов.',18,gray)
svg.append('</g></svg>')
Path(sys.argv[1] if len(sys.argv)>1 else src/'transition.svg').write_text('\n'.join(svg)+'\n')
