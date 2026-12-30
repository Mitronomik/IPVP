"""Produce a dependency-free comparison of predeclared sensor contrasts."""
from pathlib import Path
import json


def figure(data):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="508" viewBox="0 0 1040 508" role="img" aria-labelledby="name description">',
           '<title id="name">Дополнительные проверки после скрытого сбоя</title>',
           '<desc id="description">Средние разности и парные интервалы. Две панели дают устойчивый положительный эффект только при пустом ответе датчика в исправной системе.</desc>',
           '<rect width="1040" height="508" fill="#fafbfc"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#192d3a">']
    def label(x,y,s,size=16,bold=400,anchor='start',color='#192d3a'):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{bold}">{s}</text>')
    def line(x,y,r,z,c='#d5dee4',w=1):
        svg.append(f'<path d="M{x} {y} L{r} {z}" stroke="{c}" stroke-width="{w}"/>')
    def axis(v):
        return round(489+420*v,2)
    label(30,40,'Как меняется число проверок после скрытого сбоя',26,700)
    label(30,73,'Разность между сбоем и исправной системой за пять шагов после перехода',17)
    for y in (122,217,312,407):
        line(30,y,1010,y)
    for i in range(-2,5):
        x = axis(i*.2)
        line(x,122,x,407,'#607889' if i==0 else '#d5dee4',2 if i==0 else 1)
        label(x,435,'0' if not i else f'{i*.2:+.1f}'.replace('.',',').replace('-','−'),14,500,'middle')
    for j,key in enumerate(('empty','reading','advice')):
        y = 170+95*j
        label(30,y+5,['Пустой ответ','Всегда есть диагноз','Диагноз и совет'][j],17,600)
        for k,name in enumerate(('test','confirm')):
            row = data[name]['tests'][key]
            yy = y-16+32*k
            color = ['#006c77','#9d451c'][k]
            if j==0:
                x = 600+128*k
                svg.append(f'<circle cx="{x}" cy="101" r="6" fill="{color}"/>')
                label(x+12,106,name,16,600,color=color)
            line(axis(row['low']),yy,axis(row['high']),yy,color,3)
            svg.append(f'<circle cx="{axis(row["mean"])}" cy="{yy}" r="6" fill="{color}"/>')
            label(982,yy+6,f'{row["mean"]:+.3f}'.replace('.',',').replace('-','−'),17,600,'end',color)
    label(30,478,'Линии показывают парные 95% интервалы. В каждой панели 128 новых стартов D0.',16,400,color='#495e6d')
    return '\n'.join(svg+['</g>','</svg>'])+'\n'


if __name__=='__main__':
    root = Path(__file__).parent
    print(figure(json.loads((root/'shift/summary.json').read_text())),end='')
