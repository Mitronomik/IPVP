"""Render paired differences in accuracy from original event files."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from recheck import temporal


def curves(root):
    cells = temporal(Path(root)/'results')['cells']['strong']
    return [[cells[m]['estimates']['vs_'+p] for p in ('w4','w12','w32','shift','full')]
            for m in ('stable','single','triple')]


def fmt(v,n=3):
    return f'{v:+.{n}f}'.replace('.',',').replace('-','−') if v else '0'


def render(data):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="630" viewBox="0 0 1140 630" role="img" aria-labelledby="title description">',
             '<title id="title">Когда выбор глубины памяти помогает</title>',
             '<desc id="description">При одной смене сеть опережает все три постоянных окна. В стабильной среде выигрывает окно 32, при трёх сменах окно 12.</desc>',
             '<rect width="100%" height="100%" fill="#fafcfd"/>',
             '<g font-family="DejaVu Sans, Arial, sans-serif">']
    ink,muted = '#172d44','#475c71'
    def label(x,y,t,size=17,weight=400,color=ink,anchor='start'):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{t}</text>')
    def line(x,y,r,b,stroke,width=1):
        parts.append(f'<line x1="{x}" x2="{r}" y1="{y}" y2="{b}" stroke="{stroke}" stroke-width="{width}"/>')
    label(32,43,'Когда выбор глубины памяти помогает',29,700)
    label(32,77,'Точность сети минус точность контрольного метода, п. п.  ·  Сильный сигнал',19,400,muted)
    labels = ['Окно 4','Окно 12','Окно 32','Сдвиг длин','Сеть этапа 08']
    label(32,126,'Сравнение',18,600)
    for row,text in enumerate(labels):
        y = 207+row*73
        line(32,y-34,1108,y-34,'#d7e1e9')
        label(32,y+4,text,18,600)
    line(32,538,1108,538,'#d7e1e9')
    for col,name in enumerate(('Без смен','Одна смена','Три смены')):
        origin = 305+305*col
        def px(v):
            assert -.56<=v<=1.14
            return round(origin+v*153,2)
        label(origin+43,126,name,19,700,ink,'middle')
        for tick in (-.5,0,.5,1.):
            x = px(tick)
            line(x,173,x,538,'#8599a9' if tick==0 else '#e4e9ef',1.8 if tick==0 else 1)
            label(x,157,fmt(tick,1),15,400,muted,'middle')
        for i,s in enumerate(data[col]):
            y = 198+73*i
            lo,mid,hi = [100*s[k] for k in ('low','mean','high')]
            assert lo<=mid<=hi
            color = '#026951' if lo>0 else '#a43e20' if hi<0 else '#53677e'
            line(px(lo),y,px(hi),y,color,3)
            for x in (px(lo),px(hi)):
                line(x,y-6,x,y+6,color,2)
            parts.append(f'<circle cx="{px(mid)}" cy="{y}" r="6" fill="{color}"/>')
            label(px(mid),y+26,fmt(mid),16,600,color,'middle')
    label(32,575,'Правее нуля выигрывает сеть, левее — контроль. Серый интервал включает ноль.',17)
    label(32,604,'Точка — среднее по 13 парным линиям. Отрезок — 95% интервал для отдельного сравнения.',16,400,muted)
    parts.append('</g></svg>')
    svg = '\n'.join(parts)+'\n'
    ET.fromstring(svg)
    return svg


if __name__=='__main__':
    print(render(curves(sys.argv[1])),end='')
