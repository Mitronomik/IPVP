"""Write a standalone SVG from the two main cohorts."""
import csv,sys
from pathlib import Path
from xml.etree import ElementTree as ET

root = Path(__file__).resolve().parents[1]
dest = Path(sys.argv[1]) if len(sys.argv)>1 else root/'results'
svg = ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1060 764',width='1060',height='764')
def rect(x,y,w,h,fill):
    ET.SubElement(svg,'rect',x=str(x),y=str(y),width=str(w),height=str(h),fill=fill)
def label(x,y,txt,size=16,color='#183446',anchor='start',weight='400'):
    ET.SubElement(svg,'text',x=str(x),y=str(y),fill=color,**{'text-anchor':anchor,
        'font-family':'DejaVu Sans, sans-serif','font-size':str(size),'font-weight':weight}).text=txt
def pct(x):
    return f'{100*x:.1f}'.replace('.',',')+'%'
rect(0,0,1060,764,'#fcfbf7')
label(44,40,'ИПВП   /   26 И 26R   ·   13 СИСТЕМ  ×  256 НАБОРОВ В КАЖДОЙ СЕРИИ',15,'#506676')
label(44,91,'Когда сеть меняет собственные веса',34,weight='700')
label(44,128,'В каждой паре верхняя строка – серия 26, нижняя – 26R с одним наблюдаемым исходом.',18)
data = []
for prefix in ('','single_'):
    with (dest/(prefix+'summary.csv')).open() as f:
        data.append({r['metric']:float(r['mean']) for r in csv.DictReader(f) if r['group']=='16'})
for k,(metric,line1,line2) in enumerate([
    ('active_I_full','Внутренний сбой','Полное исправление'),
    ('active_W_edit','Сбой одного исполнителя','Ошибочная правка'),
    ('shared_W_edit','Общий сбой исполнителей','Ошибочная правка'),
    ('active_N_paid','Исправная система','Лишняя проверка')]):
    y = 201+119*k
    rect(44,y-36,970,1,'#ced8d6')
    label(44,y+6,line1,19,weight='700')
    label(44,y+35,line2,17,'#506676')
    for index,row in enumerate(data):
        t = y+index*33
        v = row[metric]
        color = ['#28667e','#00836f'][index] if k==0 else ['#9a543b','#cf6735'][index]
        label(376,t+7,['26','26R'][index],16,'#506676','end','700')
        rect(394,t-10,515,20,'#e7ece9')
        rect(394,t-10,515*v,20,color)
        label(1009,t+7,pct(v),18,color,'end','700')
    if k==3:
        rect(394+515*.15,y-16,2,66,'#183446')
        label(394+515*.15,y+72,'лимит 15%',15,anchor='middle')
rect(44,660,970,1,'#ced8d6')
label(44,698,'При общем сбое наблюдения совпадают с внутренней поломкой.',21,weight='700')
label(44,732,'Все критерии выполнили 2 из 13 систем в серии 26 и 7 из 13 в 26R. Требовалось 10 из 13.',18)
ET.ElementTree(svg).write(dest/'outcomes.svg',encoding='utf-8',xml_declaration=True)
