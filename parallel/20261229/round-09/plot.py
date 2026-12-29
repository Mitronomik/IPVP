"""Reproduce the paired temporal comparison directly from archived decisions."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from recheck import temporal


def curves(root):
    cells = temporal(Path(root)/'results')['cells']
    return [[cells[w][m]['estimates']['vs_balanced'] for w in ('strong','weak')]
            for m in ('stable','single','triple')]


def fmt(x, digits=3):
    return f'{x:+.{digits}f}'.replace('.',',').replace('-','−') if x else '0'


def render(values):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="552" viewBox="0 0 1000 552" role="img" aria-labelledby="t d">',
           '<title id="t">Разность точности сети и сбалансированного правила</title>',
           '<desc id="d">При сильной связи сеть опережает правило в стабильной среде и уступает ему при трёх сменах.</desc>',
           '<rect width="100%" height="100%" fill="#fbfcfd"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#162c46">']
    ink, muted = '#162c46', '#475d72'
    colors = ('#006960','#854394')
    def text(x,y,s,size=16,fill=ink,weight=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{fill}" font-weight="{weight}">{s}</text>')
    def line(x,y,r,b,stroke,width=1):
        out.append(f'<line x1="{x}" x2="{r}" y1="{y}" y2="{b}" stroke="{stroke}" stroke-width="{width}"/>')
    def x(v):
        assert -.8 <= v <= .8
        return round(520+385*v,2)
    def mark(i,px,py):
        if i==0:
            out.append(f'<circle cx="{px}" cy="{py}" r="6.5" fill="{colors[i]}"/>')
        else:
            out.append(f'<path d="M {px} {py-8} l 8 8 -8 8 -8 -8 Z" fill="{colors[i]}"/>')
    text(32,40,'Как меняется преимущество сети при смене источников',25,ink,700)
    text(32,74,'Точность сети минус точность сбалансированного правила, п. п.',18,muted)
    for i,name in enumerate(('Сильная связь','Ослабленная связь')):
        mark(i,42+i*200,110)
        text(60+i*200,116,name,16,colors[i],600)
    text(966,116,'Уверенность и полезность совета',15,muted,400,'end')
    for tick in range(-3,4):
        px = x(tick/5)
        line(px,150,px,440,'#73899d' if tick==0 else '#d6dfe7',2 if tick==0 else 1)
        text(px,466,fmt(tick/5,1),15,muted,400,'middle')
    for r, label in enumerate(('Без смен','Одна смена','Три смены')):
        cy = 196+r*98
        text(32,cy+6,label,18,ink,600)
        if r:
            line(32,cy-49,966,cy-49,'#dfe6ed')
        for i,k in enumerate(values[r]):
            y = cy-17+34*i
            lo,mid,hi = [k[j]*100 for j in ('low','mean','high')]
            assert lo<=mid<=hi
            line(x(lo),y,x(hi),y,colors[i],3)
            for point in (lo,hi):
                line(x(point),y-6,x(point),y+6,colors[i],2)
            mark(i,x(mid),y)
            text(966,y+6,fmt(mid),18,colors[i],600,'end')
    text(32,505,'Точки показывают среднюю парную разность по 13 линиям, отрезки — 95% интервалы.',16,muted)
    text(32,531,'Обе стратегии платят одинаково. Выше нуля выигрывает сеть, ниже — правило.',16,muted)
    out.append('</g></svg>')
    svg = '\n'.join(out)+'\n'
    ET.fromstring(svg)
    return svg


if __name__ == '__main__':
    print(render(curves(sys.argv[1])),end='')
