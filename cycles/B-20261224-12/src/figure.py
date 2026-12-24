"""One point per decision, unfiltered means over the 16 paired policies."""
import csv,sys
from pathlib import Path
from html import escape
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('results')
with open(root/'curve-summary.csv') as f:raw=list(csv.DictReader(f))
with open(root/'period-summary.csv') as f:periods=list(csv.DictReader(f))
def avg(method,window,what):
    v=next(r for r in periods if r['method']==method and r['window']==window and r['metric']==what and r['subset']=='low')
    return ('%.2f'%(100*float(v['mean']))).replace('.',',')+'%'
navy='#16354A';main='#006F68';reserve='#AF461F';control='#5C6E88';line='#C7D5DB'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="765" viewBox="0 0 1180 765">',
    '<title>При скрытой поломке сеть выбирает резервный прибор. После ремонта доверие возвращается постепенно.</title>']
def txt(x,y,s,size=18,color=navy,weight=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans, sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(s)}</text>')
def rect(x,y,w,h,fill,r=0):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
def path(points,c,w,dash=''):
    svg.append(f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round" {dash}/>')
rect(0,0,1180,765,'#FFFFFF')
txt(44,40,'ИПВП   /   ЦИКЛ 12      •      16 СИСТЕМ      •      16 384 ПАРЫ МИРОВ',16,main,700)
txt(42,91,'Как меняется доверие к прибору',39,navy,700)
txt(44,130,'Доля обращений на вопросах с низкой оценкой собственного ответа. Цена проверки неизменна.',19,navy)
left=102;top=238;width=1032;height=308
dash='stroke-dasharray="7 7"'
for x,c,d,label in [(48,main,'','Основной прибор'),(338,reserve,'','Резервный прибор'),(667,control,dash,'Основной в мире без поломки')]:
    path(f'{x},171 {x+41},171',c,4,d)
    txt(x+56,177,label,19,c,700)
for j,(title,color) in enumerate([('Исправен · 98%','#F0F6F5'),('Скрытый сбой · 50%','#FFF0E6'),('Снова исправен · 98%','#F0F6F5')]):
    x=left+j*width/3
    rect(x,201,width/3,345,color)
    txt(x+width/6,227,title,17,navy,700,'middle')
def tx(i):return left+(i-.5)*width/96
def ty(v):return top+height*(1-v)
for i in range(0,101,20):
    y=ty(i/100)
    path(f'{left},{y} {left+width},{y}',line,1)
    txt(89,y+6,str(i)+'%',16,control,400,'end')
for j in [1,16,32,48,64,80,96]:
    txt(tx(j),573,str(j),16,control,400,'middle')
txt(615,601,'Номер задания',16,control,400,'middle')
for name,key,color,d,w in [('stable','primary',control,dash,3.3),('broken','primary',main,'',4.2),('broken','reserve',reserve,'',3.6)]:
    pts=[(int(r['step']),float(r['mean'])) for r in raw if r['method']==name and r['metric']==key]
    assert len(pts)==96
    path(' '.join(f'{tx(i):.2f},{ty(v):.2f}' for i,v in pts),color,w,d)
rect(42,626,1094,111,navy,12)
for j,(title,key) in enumerate([('Основной при сбое','primary'),('Резервный при сбое','reserve'),('Основной после ремонта','primary')]):
    x=66+353*j
    txt(x,656,title,18,'#DBEBF1',700)
    txt(x,700,avg('broken','49-64' if j<2 else '81-96',key),31,'white',700)
    txt(x+151,698,'шаги 49–64' if j<2 else 'шаги 81–96',16,'#DBEBF1')
(root/'trust.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
