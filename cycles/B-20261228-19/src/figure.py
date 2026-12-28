"""SVG based on the 13 network means. Does not read simulator state."""
import csv, sys
from pathlib import Path
from html import escape
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('results')
def curves(tag):
    with open(root/tag/'curves.csv') as f:
        return {(r['condition'],int(r['after'])):r for r in csv.DictReader(f) if r['panel']=='main16'}
r=curves('19R')
x=curves('19X')
dark='#172e42'
gray='#476178'
teal='#087965'
red='#b54325'
gold='#a06408'
blue='#3558ac'
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="652" viewBox="0 0 1180 652" role="img" aria-labelledby="title description">',
     '<title id="title">Реакция на сбой и вес прошлых данных</title>',
     '<desc id="description">До второго наблюдения временный сбой неотличим от смены. Через 12 шагов доля старых данных в стабильных каналах 34,9%, после смены 3,7%.</desc>',
     '<rect width="1180" height="652" fill="#f7fafb"/>',
     '<g font-family="DejaVu Sans, sans-serif">']
def label(x,y,s,size=16,c=dark,bold=False,align='start'):
    out.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{c}" font-weight="{700 if bold else 400}">{escape(s)}</text>')
def line(x1,y1,x2,y2,c,w=1,dash=''):
    out.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}" fill="none"/>')
def dot(x,y,c,size):
    out.append(f'<circle cx="{x}" cy="{y}" r="{size}" fill="{c}"/>')
label(42,40,'ИПВП   /   19R   +   19X                                 13 сетей   ·   96 миров на сеть',16,gray,True)
label(40,91,'Когда сеть меняет прогноз и что остаётся в памяти',34,dark,True)
label(42,128,'Пока длится сбой, сеть получает те же показания, что и при настоящей смене режима.',18,gray)
for j in range(2):
    origin=42+570*j
    left=origin+54
    right=left+428
    def X(t):return left+(t-1)*428/15
    def Y(v):return 486-220*v
    label(origin,188,['Как часто сеть меняет вывод','Доля прежних данных в памяти'][j],21,dark,True)
    label(origin,218,['Доля прогнозов по другую сторону порога 50%','Доля в текущем весе всех наблюдений'][j],16,gray)
    if not j:
        out.append(f'<rect x="{left}" y="266" width="{X(2)-left}" height="220" fill="#e1e9ef"/>')
    for v in (0,.25,.5,.75,1):
        line(left,Y(v),right,Y(v),'#cddbe3')
        label(left-9,Y(v)+5,f'{v*100:.0f}%',14,gray,False,'end')
    for t in (1,2,4,6,8,10,12,14,16):
        label(X(t),511,str(t),15,gray,t==12,'middle')
    line(X(12),252,X(12),486,gray,1.3,'4 4')
    if not j:
        lines=[(r,'step',red,'Смена режима',''),(r,'two',blue,'Двойной сбой',''),(r,'eight',gold,'Сбой на 8 шагов','6 5')]
    else:
        lines=[(r,'stable',teal,'Стабильно',''),(r,'step',red,'Смена режима',''),(x,'stable',gray,'Стабильно, 19X','6 5')]
    for i,(data,cond,col,name,dash) in enumerate(lines):
        vals=[float(data[cond,t]['old' if j else 'crossed']) for t in range(1,17)]
        for t in range(1,16):
            if not j and i==2 and t<8:continue
            line(X(t),Y(vals[t-1]),X(t+1),Y(vals[t]),col,3.8,dash)
        dot(X(12),Y(vals[11]),col,5)
        loc=origin+([0,174,340] if not j else [0,150,320])[i]
        line(loc,548,loc+22,548,col,3.6,dash)
        label(loc+29,554,name,15,col,True)
    label((left+right)/2,592,'Число новых наблюдений',16,gray,False,'middle')
label(42,631,'Пунктир по вертикали отмечает 12-е наблюдение. Контроль 19X использует прежние сети на тех же данных.',16,gray)
out.append('</g></svg>')
(root/'memory.svg').write_text('\n'.join(out)+'\n')
