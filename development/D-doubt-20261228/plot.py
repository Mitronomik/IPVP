"""Render exact tick patterns of both probes and all informative controllers."""
import csv
from pathlib import Path
rows=[r for r in csv.DictReader(open('results/probes.csv')) if r['coin']=='0']
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1090" height="700" viewBox="0 0 1090 700">',
'<rect width="1090" height="700" fill="#f8fafc"/>','<g font-family="DejaVu Sans, sans-serif">']
def txt(x,y,text,size=16,col='#173049',weight=400,anchor='start'):
    s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{col}" font-weight="{weight}">{text}</text>')
def line(x,y,x1,y1,color,w=1):
    s.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="{w}"/>')
def x(t):return 150+14*(t-1)
txt(44,40,'ИПВП   /   D-doubt-01     •     Синтетическая проверка поведения',17,'#48627b')
txt(44,84,'Когда сеть перепроверяет своё мнение',32,weight=700)
txt(44,120,'Каждая точка – платная проверка. Между точками сеть не получает информации.',18)
for v,top in [('0',173),('1',423)]:
    txt(44,top,'Все ответы подтверждают первоначальное убеждение' if v=='0' else 'Только первая проверка опровергает первоначальное убеждение',20,weight=600)
    for t in (1,8,16,24,32,40,48,56,64):
        line(x(t),top+20,x(t),top+188,'#d7e1eb')
        txt(x(t),top+208,str(t),14,'#566b82',anchor='middle')
    for j,r in enumerate(z for z in rows if z['invert_first']==v):
        yy=top+36+28*j
        txt(46,yy+5,r['seed']+'  /  '+r['initial'],16)
        line(x(1),yy,x(64),yy,'#dae4ec')
        for k,t in enumerate(map(int,r['ticks'].split())):
            c='#bb441d' if v=='1' and k==0 else '#007568'
            s.append(f'<circle cx="{x(t)}" cy="{yy}" r="5.2" fill="{c}"/>')
txt(44,676,'Слева – номер обучения и исходный лидер. Внизу – шаг потока. Красным отмечено опровержение.',16)
s.append('</g></svg>')
Path('results/ticks.svg').write_text(''.join(s))
