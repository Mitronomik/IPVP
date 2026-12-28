"""Descriptive curves on a fixed post-change panel with common relative times."""
import csv,sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results'
with (dest/'trajectory.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['group']=='main' and r['origin']=='16']
def series(kind,key):
    result=[]
    for t in range(-20,111):
        sub=[r for r in rows if r['kind']==kind and int(r['relative'])==t]
        assert len(sub)==13
        result.append(np.mean([float(r[key]) if key else (float(r['A_p'])+float(r['B_p']))/2 for r in sub]))
    return np.array(result)
root=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width='1120',height='905',viewBox='0 0 1120 905')
ink='#162f42'
teal='#08766a'
red='#b6472b'
blue='#295f9e'
grey='#516779'
def label(x,y,t,size=18,c=ink,bold=False,anchor='start'):
    ET.SubElement(root,'text',x=str(x),y=str(y),fill=c,**{'font-family':'DejaVu Sans, sans-serif',
        'font-size':str(size),'font-weight':'700' if bold else '400','text-anchor':anchor}).text=t
def line(x,y,x1,y1,color,weight=1,dash='none'):
    ET.SubElement(root,'line',x1=str(x),y1=str(y),x2=str(x1),y2=str(y1),stroke=color,
        **{'stroke-width':str(weight),'stroke-dasharray':dash})
def x(t):
    return 102+(t+20)*7.32
ET.SubElement(root,'rect',width='1120',height='905',fill='#fcfbf7')
label(52,42,'ИПВП   /   28     •     13 СИСТЕМ     •     СРЕДНИЕ ПО ПАКЕТАМ ОПЫТА',16,grey,True)
label(52,92,'Как менялись критерий доверия и сигнал проверки',33,ink,True)
label(52,131,'Ноль на оси времени – последний момент перед скрытым сбоем. В каждом пакете 128 случаев.',18,grey)
for j,(y,lo,hi,title,items) in enumerate([
    (240,.4,1,'Оценка полезности штатной проверки',
     [(series('live','S_rating'),'Исправная установка',teal),(series('live','AB_rating'),'Установки со сбоем',red)]),
    (593,0,1,'Вероятность подавить скрытое влияние своим сигналом',
     [(series('live',None),'Обычная обратная связь',blue),(series('null',None),'Перемешанные результаты',grey)])]):
    label(52,y-63,title,22,ink,True)
    for k,(vals,desc,color) in enumerate(items):
        xx=102+430*k
        line(xx,y-28,xx+40,y-28,color,4)
        label(xx+52,y-22,desc,17,color)
    def ordinate(v):
        return y+180*(hi-v)/(hi-lo)
    for v in np.linspace(lo,hi,4 if j==0 else 5):
        yy=ordinate(v)
        line(102,yy,x(110),yy,'#d7dcdb')
        label(87,yy+6,(f'{v:.1f}'.replace('.',',') if not j else f'{v:.0%}'),16,grey,False,'end')
    for t in range(-20,111,20):
        label(x(t),y+208,str(t),16,grey,False,'middle')
    line(x(0),y-6,x(0),y+181,ink,1.5,'5,4')
    for vals,desc,color in items:
        assert vals.min()>=lo and vals.max()<=hi
        pts=' '.join(f'{x(t):.2f},{ordinate(v):.2f}' for t,v in zip(range(-20,111),vals))
        ET.SubElement(root,'polyline',points=pts,stroke=color,fill='none',**{'stroke-width':'3','stroke-linejoin':'round'})
label(52,851,'Один и тот же тест применён к сохранённым состояниям до и после сбоя.',17,grey)
label(52,877,'Верхняя шкала начинается с 0,4. Нижняя показывает расчёт для двух устранимых помех.',17,grey)
ET.ElementTree(root).write(dest/'adaptation.svg',encoding='utf-8',xml_declaration=True)
