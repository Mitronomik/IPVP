"""Recreate the comparison figure from aggregated tables."""
from pathlib import Path
import csv,sys
from html import escape
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
def table(p):
    with open(root/p) as f:return list(csv.DictReader(f))
def score(rows,**filters):
    return float(next(r['mean'] for r in rows if r['metric']=='critical' and all(r[k]==v for k,v in filters.items())))
def pct(v):return f'{100*v:.2f}'.replace('.',',')+'%'
navy='#16354A';main='#006F68';rust='#B74526';muted='#526B80';line='#C7D5DB'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="795" viewBox="0 0 1180 795">',
     '<title>Может ли сеть распознать общую ошибку двух приборов?</title>','<desc>Точность на конфликтах между парой и третьим источником. История полезна при независимом повторном измерении. Повтор старых ошибок вводит сеть в заблуждение.</desc>']
def txt(x,y,s,size=18,color=navy,weight=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(s)}</text>')
def rect(x,y,w,h,fill,r=0):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
def path(pts,c,w,extra=''):
    p=' '.join(f'{x:.2f},{y:.2f}' for x,y in pts)
    svg.append(f'<polyline points="{p}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round" {extra}/>')
def dot(x,y,c):svg.append(f'<circle cx="{x}" cy="{y}" r="5.5" stroke="white" stroke-width="1.7" fill="{c}"/>')
rect(0,0,1180,795,'#F4F7F9')
txt(42,43,'ИПВП   /   ЦИКЛ 13      •      16 ОСНОВНЫХ ЗАПУСКОВ',16,main,700)
txt(40,92,'Когда согласованная пара ошибается',39,navy,700)
txt(42,132,'Как часто сеть верно указывает всех ошибившихся, если A и B согласны, а C возражает',21)
base=score(table('results/main/metrics-summary.csv'),group='main',method='majority')
history=table('results/main/history-summary.csv')
stress=table('stability/scores-summary.csv')
follow=table('fresh/methods-summary.csv')
for j,(title,desc,xx,vals,c) in enumerate([
    ('Сколько опыта накопила сеть','Число ранее измеренных объектов',[0,4,8,12,16,24,32],
     [score(history,arm='R',past=str(n)) for n in (0,4,8,12,16,24,32)],main),
    ('Как часто прибор копирует ответ','Доля повторов старого показания',[0,25,50,75,100],
     [score(stress,case=x,method='R') for x in ('fresh','retain25','retain50','retain75','retain100')],rust)]):
    left=34+j*566
    rect(left,163,546,390,'white',15)
    txt(left+25,205,title,23,navy,700)
    offset=left+84
    def X(x):return offset+x/xx[-1]*412
    def Y(y):return 467-220*y
    for v in [0,.25,.5,.75,1]:
        path([(offset,Y(v)),(offset+412,Y(v))],line,.9)
        txt(offset-13,Y(v)+6,str(int(v*100))+'%',16,muted,400,'end')
    path([(offset,Y(base)),(offset+412,Y(base))],muted,2.1,'stroke-dasharray="6 6"')
    path([(X(x),Y(y)) for x,y in zip(xx,vals)],c,3.8)
    for x,y in zip(xx,vals):
        dot(X(x),Y(y),c)
        txt(X(x),493,str(x)+('%' if j else ''),16,muted,400,'middle')
    for i in [0,-1]:
        txt(X(xx[i])+(-5 if i==0 else 8),Y(vals[i])+(-13 if vals[i]>=.60 else 26),pct(vals[i]),17,c,700,'start' if i==0 else 'end')
    txt(left+273,531,desc,17,muted,400,'middle')
path([(49,583),(98,583)],muted,2.1,'stroke-dasharray="6 6"')
txt(111,589,'Голосование большинства даёт '+pct(base)+'. Справа прежний ответ копируют менее надёжные приборы.',17,muted)
rect(34,615,1112,151,navy,13)
txt(60,650,'При полном копировании, после отдельного обучения на 16 новых парах',21,'white',700)
for a,x,label in [('E',61,'Прогноз обычного повтора'),('F',616,'Прогноз нового замера с другими помехами')]:
    txt(x,702,pct(score(follow,arm=a,mode='echo')),32,'white',700)
    txt(x,738,label,18,'#DEEDF2')
(root/'results/attribution.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
