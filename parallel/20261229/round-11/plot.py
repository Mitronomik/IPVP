"""Regenerate the two paired temporal comparisons directly from the 26 event archives."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from recheck import temporal


def curves(root):
    worlds = temporal(Path(root)/'results')['worlds']
    return [[[worlds[w]['estimates'][metric+period] for w in ('strong','weak')]
             for period in ('early','delay','middle','later','late')]
            for metric in ('D_','vs_paired_')]


def fmt(x, digits=2):
    if abs(x)<.5*10**(-digits):
        return '0'
    return f'{x:+.{digits}f}'.replace('.',',').replace('-','−')


def render(values):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="700" viewBox="0 0 1180 700" role="img" aria-labelledby="t d">',
           '<title id="t">Реакция сети на скрытую смену источников</title>',
           '<desc id="d">На шагах 17–28 при сильной связи сеть читает на 2,09 проверки меньше и выигрывает 0,66 процентного пункта точности.</desc>',
           '<rect width="100%" height="100%" fill="#fbfcfe"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']
    ink,muted = '#162d46','#495f73'
    colors = ('#00695d','#804093')
    def text(x,y,s,size=16,weight=400,fill=ink,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{fill}" font-weight="{weight}">{s}</text>')
    def line(x,y,r,b,stroke,width=1):
        out.append(f'<line x1="{x}" x2="{r}" y1="{y}" y2="{b}" stroke="{stroke}" stroke-width="{width}"/>')
    def mark(i,px,py):
        if i==0:
            out.append(f'<circle cx="{px}" cy="{py}" r="6" fill="{colors[i]}"/>')
        else:
            out.append(f'<path d="M {px} {py-7} l 7 7 -7 7 -7 -7 Z" fill="{colors[i]}"/>')
    text(32,43,'Как меняется глубина чтения после скрытой смены источников',27,700)
    text(32,78,'Сила связи между уверенностью памяти и полезностью совета',18,400,muted)
    for i,name in enumerate(('Сильная','Ослабленная')):
        mark(i,43+i*170,112)
        text(61+i*170,118,name,17,600,colors[i])
    text(1148,118,'Средние и 95% интервалы по 13 парным линиям',16,400,muted,'end')
    text(32,170,'Шаги',18,700)
    text(180,170,'Сокращение окна, проверок',19,700)
    text(685,170,'Выигрыш в точности, п. п.',19,700)
    out.append('<rect x="22" y="292" width="1136" height="76" rx="8" fill="#eaf2f8"/>')
    for r,label in enumerate(('1–12','17–28','33–44','49–60','65–76')):
        y = 252+78*r
        text(32,y+6,label,18,700 if r==1 else 500)
        if r:
            line(30,y-39,1150,y-39,'#d7e1e9')
    for col,ticks in enumerate(([-1,0,1,2,3],[-.3,0,.3,.6,.9])):
        start = (180,685)[col]
        def px(x):
            p = start+((x+1)*79 if not col else (x+.4)*247)
            assert start-1<=p<=start+362
            return round(p,2)
        for t in ticks:
            x = px(t)
            line(x,215,x,601,'#778ea4' if t==0 else '#d3dfe9',2 if t==0 else 1)
            text(x,202,fmt(t,col),15,400,muted,'middle')
        for r,group in enumerate(values[col]):
            for i,rec in enumerate(group):
                y = 237+78*r+30*i
                a,m,b = [rec[k]*(100 if col else 1) for k in ('low','mean','high')]
                assert a<=m<=b
                line(px(a),y,px(b),y,colors[i],3)
                for x in (px(a),px(b)):
                    line(x,y-5,x,y+5,colors[i],2)
                mark(i,px(m),y)
                text(start+452,y+6,fmt(m),17,600,colors[i],'end')
    text(32,642,'Слева положительное значение означает, что после смены сеть читает меньше прошлых проверок.',17)
    text(32,672,'Справа сеть сравнивается с агентом, который использует длину окна из парного мира без смены.',17)
    out.append('</g></svg>')
    svg = '\n'.join(out)+'\n'
    ET.fromstring(svg)
    return svg


if __name__=='__main__':
    print(render(curves(sys.argv[1])),end='')
