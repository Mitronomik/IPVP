"""Plot the measured CDF of first beneficial probe in the two real-failure windows."""
import json
from pathlib import Path
import sys
import numpy as np


def render(folder):
    report = json.loads((folder/'summary.json').read_text())
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="676" viewBox="0 0 1000 676">',
           '<title>Первая полезная проба в D-routing-23</title>',
           '<desc>Накопленная доля линий с первой полезной покупкой за шесть решений с момента сбоя.</desc>',
           '<rect width="1000" height="676" fill="#ffffff"/>',
           '<g font-family="Arial, Helvetica, sans-serif" fill="#17283c">']

    def label(x,y,s,size=16,align='start',weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{weight}">{s}</text>')

    def line(x,y,x1,y1):
        svg.append(f'<path d="M{x} {y} L{x1} {y1}" stroke="#dce3ec" fill="none"/>')

    def series(points,k):
        color,dash = [('#007a66','none'),('#ae410b','8 5'),('#6244ba','3 5'),('#225389','10 5 2 5')][k]
        coords = ' '.join(f'{x:.2f},{y:.2f}' for x,y in points)
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" stroke-dasharray="{dash}"/>')
        for x,y in points:
            svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="3" fill="{color}"/>')

    modes = ['full','h22','calibrated','rare']
    label(32,34,'К какому шагу проверка окупилась',21,weight=700)
    for k,(x,name) in enumerate([(460,'Full'),(570,'H22'),(675,'Порог H22'),(830,'Редкий график')]):
        series([(x,27),(x+34,27)],k)
        label(x+44,33,name)
    label(32,61,'Доля линий с полезной пробой после начала сбоя, включая шаг 0. В каждой панели 128 линий.',16)
    for j,panel in enumerate(('test','confirm')):
        for w,(event,title) in enumerate([('visible','W4 · Сигнал усилился'),('hidden','W9 · Сигнал не изменился')]):
            x0,y0 = 74+w*486,124+j*258
            label(x0,y0-20,f'{title}  /  {panel}',18,weight=700)
            for x in range(6):
                xx = x0+78*x
                line(xx,y0,xx,y0+180)
                label(xx,y0+201,str(x),15,'middle')
            for n in range(0,101,20):
                yy = y0+180-n*1.8
                line(x0,yy,x0+390,yy)
                label(x0-10,yy+5,str(n)+'%',15,'end')
            for k,mode in enumerate(modes):
                counts = report[panel]['policy'][mode]['events'][event]['delay_counts']
                assert len(counts)==7 and sum(counts)==128
                vals = np.cumsum(counts[:6])/128
                series([(x0+78*i,y0+180-180*v) for i,v in enumerate(vals)],k)
    label(504,629,'Шаг относительно начала сбоя',17,'middle')
    label(504,656,'На шаге 0 покупатель ещё не знает, отличается ли мир от исправной копии.',15,'middle')
    svg.extend(['</g>','</svg>'])
    return '\n'.join(svg)+'\n'


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B figure23.py ROUTE_RESULTS > figure.svg')
    print(render(Path(sys.argv[1])),end='')
