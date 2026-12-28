"""Generate the figure from the group-level tables."""
from pathlib import Path
import csv,sys
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results'
def rows(prefix):
    with (out/(prefix+'summary.csv')).open() as f:
        return {r['metric']:tuple(float(r[k])*100 for k in ('mean','lo','hi'))
                for r in csv.DictReader(f) if r['group']=='16'}
base=rows('')
memory=rows('memory_')
f=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="640" viewBox="0 0 1060 640">',
   '<title>Влияние выбора пробы на вероятность успеха в режимах L и P</title>',
   '<rect width="1060" height="640" fill="#f7f8f6"/>']
ink='#183346'
green='#007468'
muted='#486578'
def label(x,y,s,size=18,color=ink,weight=400,anchor='start'):
    f.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans,sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}">{s}</text>')
def line(x,y,x1,y1,color,width=1):
    f.append(f'<path d="M{x} {y} L{x1} {y1}" stroke="{color}" stroke-width="{width}"/>')
num=lambda x:f'{x:.2f}'.replace('.',',')
label(42,43,'ИПВП   /   32 + 32B      •      13 систем   /   208 эпизодов',16,green,700)
label(40,88,'Что даёт новая комбинация воздействий?',32,ink,700)
label(42,126,'Ожидаемый успех на новых сценах, среднее по двум скрытым правилам L и P',19,muted)
pos=lambda v:438+(v-50)*11.8
for tick in range(50,91,10):
    x=pos(tick)
    line(x,184,x,465,'#d7e1e3')
    label(x,173,str(tick)+'%',16,muted,anchor='middle')
items=[('Одна случайная проба',base['LP_random']),
       ('Перемешаны исходы разведки',base['LP_permuted']),
       ('Прямой прогноз после разведки',base['LP_direct']),
       ('Тот же объём случайных проб',base['LP_full']),
       ('Лучшая из испытанных по прогнозу',memory['LP_replay']),
       ('Новая комбинация',base['LP_actual'])]
for i,(text,(mean,lo,hi)) in enumerate(items):
    y=205+i*49
    color=green if i==5 else ink if i==4 else muted
    label(42,y+6,text,18,color,700 if i==5 else 400)
    line(pos(50),y,pos(mean),y,'#9ccfc4' if i==5 else '#c6d6de',11)
    line(pos(lo),y,pos(hi),y,color,3)
    f.append(f'<circle cx="{pos(mean)}" cy="{y}" r="5" fill="{color}"/>')
    label(1016,y+6,num(mean)+'%',19,color,700,'end')
mean,lo,hi=memory['LP_gain']
f.append('<rect x="36" y="488" width="987" height="76" rx="8" fill="#dcefe9"/>')
label(54,519,'Выигрыш синтеза над повтором выбранной пробы',20,green,700)
label(54,546,'Парный 95% интервал по системам от +'+num(lo)+' до +'+num(hi)+' п. п.',17,green)
label(998,539,'+'+num(mean)+' п. п.',29,green,700,'end')
label(42,600,'Шкала начинается с 50% – уровня привычного действия. Отрезки у точек показывают',16,muted)
label(42,622,'95% интервалы средних. Сравнение с повтором в 32B использует те же эпизоды.',16,muted)
(out/'probe.svg').write_text('\n'.join(f+['</svg>','']))
