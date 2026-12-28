"""Generate the figure from the 27A primary cohort."""
from pathlib import Path
from xml.etree import ElementTree as ET
import csv, sys
dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results'
with (dest/'paid_summary.csv').open() as f:
    data={r['metric']:float(r['mean']) for r in csv.DictReader(f) if r['group']=='16'}
svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1100 760',width='1100',height='760')
ink='#152f45'
muted='#4c6274'
blue='#1c6685'
green='#147463'
red='#b94930'
def box(x,y,w,h,c):
    ET.SubElement(svg,'rect',x=str(x),y=str(y),width=str(w),height=str(h),fill=c)
def label(x,y,t,size=18,c=ink,bold=False,anchor='start'):
    ET.SubElement(svg,'text',x=str(x),y=str(y),**{'font-family':'DejaVu Sans, sans-serif',
        'font-size':str(size),'font-weight':'700' if bold else '400','fill':c,'text-anchor':anchor}).text=t
def bar(y,t,key,c):
    v=data[key]
    label(48,y,t,18)
    box(503,y-17,432,20,'#e1e9e9')
    box(503,y-17,432*v,20,c)
    label(1046,y,f'{100*v:.2f}%'.replace('.',','),20,c,True,'end')
box(0,0,1100,760,'#fbfcfa')
label(48,42,'ИПВП   /   27А      •      13 СИСТЕМ      •      3 328 НАБОРОВ ПО ПЯТЬ СИТУАЦИЙ',16,muted,True)
label(48,98,'Как сеть различала два источника ошибки',35,ink,True)
label(48,138,'Внутренний дефект и внешний сбой давали одинаковые результаты штатных проверок.',19,muted)
label(48,202,'Что удалось сделать',23,ink,True)
bar(249,'Найти независимую комбинацию','active_target',green)
bar(297,'Восстановить повреждённые веса','active_repair',green)
bar(345,'Обойти общий внешний сбой','active_bypass',green)
bar(393,'Отложить правку при нехватке данных','active_Wm_wait',blue)
label(48,433,'Первые три строки относятся к задачам с доступным обходом. В четвёртой обхода нет.',17,muted)
box(48,462,998,1,'#c9d6d8')
label(48,508,'Как часто сеть меняла исправные веса при внешнем сбое',23,ink,True)
bar(558,'Независимый обход доступен','active_W_edit',red)
bar(605,'Измерения показывают, что обхода нет','active_Wm_edit',red)
bar(652,'Скрытый путь искажает новую проверку','hidden_W_edit',red)
label(48,716,'В последнем случае калибровка давала ложное основание доверять проверке.',19,muted)
ET.ElementTree(svg).write(dest/'outcomes.svg',encoding='utf-8',xml_declaration=True)
