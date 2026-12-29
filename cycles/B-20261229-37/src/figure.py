"""Allocation in two paired transitions. No external fonts or libraries required."""
from pathlib import Path
import sys,csv
root=Path(__file__).resolve().parents[1]/'results'
out=Path(sys.argv[1]) if len(sys.argv)>1 else root
def table(file):
    with (root/file).open() as f:
        return [r for r in csv.DictReader(f) if r['group']=='16']
phases=table('allocation.csv')
means=[r for r in table('summary.csv') if r['policy']=='network']
ink='#17354B'
grey='#496479'
colors=['#2360AE','#A34714','#007769']
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="830" viewBox="0 0 1060 830">',
     '<title>ИПВП 37. Как меняется распределение времени по мере смены среды</title>',
     '<rect width="1060" height="830" rx="8" fill="#F6F9FC"/>']
def label(x,y,s,size=18,color=ink,bold=400,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans,sans-serif" font-size="{size}" fill="{color}" font-weight="{bold}" text-anchor="{anchor}">{s}</text>')
def rect(x,y,w,h,color):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
def bar(top,left,name,row,width=710):
    label(38,top+22,name,17)
    for k,color in zip('NRA',colors):
        frac=float(row[k])
        w=round(width*frac,2)
        rect(left,top,w,32,color)
        text=('%0.1f'%(frac*100)).replace('.',',')
        label(round(left+w/2,2),top+22,text,14 if w<45 else 16,'#FFFFFF',700,'middle')
        left+=w
label(38,41,'ИПВП   /   37       •       13 систем, 6 656 основных эпизодов',17,grey)
label(38,89,'Как сеть распределила 24 хода',34,ink,700)
for i,(x,name) in enumerate([(38,'Новые задачи'),(286,'Пересмотр отказов'),(617,'Применение знаний')]):
    rect(x,120,18,18,colors[i])
    label(x+28,136,name,18)
label(1020,136,'Доли в %',16,grey,400,'end')
for j,(world,title) in enumerate([('NR','Сначала выгоднее новое, затем пересмотр'),('RN','Сначала выгоднее пересмотр, затем новое')]):
    y=188+j*244
    label(38,y,title,22,ink,700)
    for k,r in enumerate([r for r in phases if r['world']==world]):
        bar(y+20+44*k,228,'Ходы '+r['first']+'–'+r['last'],r,790)
    rect(212,y+101,806,2,'#90A4B5')
    label(148,y+107,'смена',14,grey)
label(38,674,'Сколько заказов можно выполнить с одним правилом',22,ink,700)
for j,(key,name) in enumerate([('two','Два заказа'),('four','Четыре заказа')]):
    bar(694+44*j,228,name,next(r for r in means if r['subset']==key),790)
label(38,806,'На двух верхних графиках условия меняются после 12-го хода. Сеть не получает сигнала о смене.',16,grey)
svg.append('</svg>')
(out/'budget.svg').write_text('\n'.join(svg)+'\n')
