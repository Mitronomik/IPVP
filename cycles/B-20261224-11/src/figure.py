"""Rebuild the figure from confirmatory data only."""
import csv
from pathlib import Path
from html import escape
def read(name):
    with open('confirm/results/'+name+'-summary.csv') as f:return [r for r in csv.DictReader(f) if r['arm']=='V']
grid=read('grid')
metrics={r['metric']:float(r['mean']) for r in read('criteria')}
cal={r['metric']:float(r['mean']) for r in read('calibration')}
navy='#142F46';teal='#08776E';rust='#B54627';muted='#465F73';line='#C7D5DB'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="700" viewBox="0 0 1160 700">',
'<title>Когда сеть покупает повторное чтение</title><desc>Подтверждающая серия V. Доля перепроверок падает с ростом цены. Чистый счёт выше случайного распределения равного бюджета.</desc>']
def txt(x,y,s,size=18,color=navy,weight=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(s)}</text>')
def rect(x,y,w,h,fill,r=0):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
def fmt(v,n=2):
    return f'{v:.{n}f}'.replace('.',',')
rect(0,0,1160,700,'#F5F8F9')
txt(44,40,'ИПВП   /   ЦИКЛ 11     •     ПОВТОР НА 16 НОВЫХ СЕТЯХ     •     МЕТОД V',16,teal,700)
txt(42,91,'Когда сеть решает перепроверить ответ',38,navy,700)
txt(44,128,'За верный ответ начисляется 1 балл. Цена проверки списывается при любом исходе.',20,muted)
rect(36,161,528,387,'white',15);rect(581,161,541,387,'white',15)
txt(62,202,'Доля проверок при разных ценах',22,navy,700)
txt(62,234,'Цена в баллах',16,muted)
txt(535,234,'Проверено',16,muted,400,'end')
rows=[r for r in grid if float(r['sigma'])==3 and r['metric']=='check']
for j,row in enumerate(rows):
    fee=float(row['fee']);p=float(row['mean'])
    y=263+j*45
    txt(62,y+6,fmt(fee,3 if j==1 else 2),18,navy,700 if fee==.2 else 400)
    rect(135,y-9,299,18,'#EDF2F3',3)
    c=rust if fee==.2 else teal
    rect(135,y-9,p*299/.6,18,c,2)
    txt(535,y+6,fmt(p*100)+'%',18,c,700,'end')
txt(606,202,'Сколько баллов остаётся',22,navy,700)
txt(606,234,'На 100 заданий при цене 0,20',16,muted)
for j,(name,metric) in enumerate([('Выбор сети','net'),('Случайно при том же бюджете','permuted'),('Никогда не проверять','never'),('Всегда проверять','always')]):
    y=263+44*j
    if j==0:rect(599,y-22,505,36,'#E6F4EF',5)
    txt(608,y+3,name,18,teal if j==0 else navy,700 if j==0 else 400)
    txt(1094,y+3,fmt(metrics[metric]*100),19,teal if j==0 else navy,700,'end')
rect(608,423,484,1,line)
txt(608,467,'+'+fmt(100*metrics['gain_random'])+' балла',30,teal,700)
txt(608,500,'за счёт выбора момента проверки',18,muted)
rect(36,566,1086,107,navy,13)
txt(61,608,'Если бы сеть сразу отвечала, она была бы права в '+fmt(100*cal['if_paid'])+'% проверенных случаев',20,'white',700)
txt(61,640,'и в '+fmt(100*cal['if_refused'])+'% пропущенных. Сравнение при цене 0,20 и одинаковом уровне помехи.',18,'#DBEBF1')
Path('results/spending.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
