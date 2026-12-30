"""Plot measured cumulative purchases in the main and null controls, using exported CSV."""
import csv
import gzip
from pathlib import Path
import sys
import numpy as np


def render(folder):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="652" viewBox="0 0 1000 652">',
           '<title>Среднее число покупок с начала жизни в D-routing-22</title>',
           '<desc>В основном мире full распределяет покупки равномернее H21. В мире без пользы тратит почти весь бюджет.</desc>',
           '<rect width="1000" height="652" fill="#ffffff"/>',
           '<g font-family="Arial, Helvetica, sans-serif" fill="#17283c">']

    def label(x,y,s,size=16,align='start',weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{weight}">{s}</text>')

    def line(x,y,x1,y1,color='#dce3ec',width=1):
        svg.append(f'<path d="M{x} {y} L{x1} {y1}" stroke="{color}" stroke-width="{width}" fill="none"/>')

    def series(points,k):
        color,dash = [('#007a66','none'),('#ae410b','8 4'),('#6244ba','3 5')][k]
        coords = ' '.join(f'{x:.2f},{y:.2f}' for x,y in points)
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3.3" stroke-linecap="round" stroke-dasharray="{dash}"/>')

    label(32,34,'Сколько проверок оплачено с начала жизни',20,weight=700)
    for k,(x,name) in enumerate([(540,'Full (12)'),(690,'H21'),(810,'Порог H21')]):
        series([(x,27),(x+40,27)],k)
        label(x+50,33,name)
    label(32,61,'Среднее по 128 линиям в каждой панели. Лимит на жизнь — 16 измерений.',16)
    for j,panel in enumerate(('test','confirm')):
        counts = np.zeros((2,3,49),int)
        rows = 0
        with gzip.open(folder/(panel+'.csv.gz'),'rt',encoding='utf-8') as stream:
            for d in csv.DictReader(stream):
                w = int(d['world'])
                if w<2:
                    rows += 1
                    counts[w,:,int(d['t'])+1] += [int(d[k])>=2 for k in ('route','legacy','threshold')]
        assert rows==128*2*48
        for w,title in enumerate(('W0 · Смена надёжности','W1 · Нет полезных проб')):
            x0,y0 = 62+w*489,124+j*256
            label(x0,y0-20,f'{title}  /  {panel}',18,weight=700)
            for x in range(0,49,12):
                xx = x0+8.5*x
                line(xx,y0,xx,y0+176)
                label(xx,y0+198,str(x),15,'middle')
            for n in range(0,17,4):
                yy = y0+176-n*11
                line(x0,yy,x0+408,yy)
                label(x0-10,yy+5,str(n),15,'end')
            for k,vals in enumerate(counts[w].cumsum(1)/128):
                series([(x0+8.5*i,y0+176-11*v) for i,v in enumerate(vals)],k)
    label(504,630,'Число завершённых шагов',17,'middle')
    svg.extend(['</g>','</svg>'])
    return '\n'.join(svg)+'\n'


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B figure22.py TABLES > figure.svg')
    print(render(Path(sys.argv[1])),end='')
