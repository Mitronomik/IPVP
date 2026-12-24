"""Small SVG based exclusively on the archived per-initialization estimates."""
import csv
from pathlib import Path
from statistics import mean

def rows(path):
    with open(path) as f:return list(csv.DictReader(f))

data=rows('results/trajectory.csv')
def fmt(x):return f'{100*x:.2f}'.replace('.',',')+'%'
svg=['''<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="800" viewBox="0 0 1060 800" role="img">
<title>Точность прогноза и переключение между приборами</title>
<desc>Точность на скрытых положениях растёт от 50 до 96 процентов. При двух неизвестных сеть чаще переходит ко второму после получения полезных сведений о первом.</desc>
<rect width="1060" height="800" fill="#f7fafb" rx="14"/>
<g font-family="DejaVu Sans,Arial,sans-serif" fill="#122f40">''']
def label(x,y,msg,size=16,weight=400,anchor='start',color='#122f40'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{msg}</text>')
def line(x,y,x1,y1,color='#d2dee3'):
    svg.append(f'<path d="M{x} {y}L{x1} {y1}" stroke="{color}" stroke-width="1"/>')
teal='#00756d';grey='#496479';blue='#375fa8';copper='#ad551d'
label(36,48,'Как сеть предсказывает то, чего ещё не видела',29,700)
label(36,83,'Средняя точность на двух скрытых положениях каждого из четырёх устойчивых приборов',18)
X=lambda v:100+v*37
Y=lambda y:419-5.8*(100*y-50)
for j in range(50,101,10):
    y=Y(j/100)
    line(100,y,692,y)
    label(82,y+6,str(j)+'%',16,400,'end',grey)
steps=(0,1,2,4,6,8,12,16)
for j in steps:
    label(X(j),451,j,15,400,'middle',grey)
label(396,485,'Число доступных ходов',16,400,'middle',grey)
for method,desc,color,loc in [('uncertain','Максимум неопределённости',grey,320),
                  ('random','Случайный выбор',copper,268),
                  ('balanced','Равномерный обход',blue,208),
                  ('active','Выбор сети',teal,151)]:
    pts=[]
    for j in steps:
        a=[float(r['accuracy']) for r in data if r['method']==method and int(r['slots'])==j]
        assert len(a)==16
        v=mean(a);pts.append((X(j),Y(v)))
    coords=' '.join(f'{x},{y}' for x,y in pts)
    dash='stroke-dasharray="6,5"' if method=='uncertain' else ''
    width=4 if method=='active' else 2.7
    svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}" {dash}/>')
    for x,y in pts:svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
    svg.append(f'<path d="M697 {pts[-1][1]} L728 {loc-6} L746 {loc-6}" stroke="{color}" fill="none" stroke-width="1.6"/>')
    label(756,loc,fmt(v),20,700,'start',color)
    label(756,loc+23,desc,16,400,'start',color)
line(36,507,1024,507)
label(36,550,'Когда сеть переключается на второй нерешённый вопрос',24,700)
label(36,579,'Дополнительная проверка с одинаковыми частотами показаний. Всего 16 384 пары решений.',16)
s=rows('followup/results/strict-means.csv')[0]
assert s['method']=='active'
for y,k,desc,clr in [(615,'fresh','После нового знания',teal),(667,'repeat','После повтора',grey)]:
    v=float(s[k])
    svg.append(f'<rect x="295" y="{y}" width="594" height="26" rx="4" fill="#dfe9ed"/><rect x="295" y="{y}" width="{594*v}" height="26" rx="4" fill="{clr}"/>')
    label(36,y+20,desc,17)
    label(1003,y+21,fmt(v),20,700,'end',clr)
label(36,738,'Во всех условиях сравнивались те же 16 сетей. Когда пробелов уже не было, сеть пропустила',16,400,'start',grey)
label(36,765,'только 31 ход из 16 384. Умение сменить вопрос и умение остановиться оценивались отдельно.',16,400,'start',grey)
svg.append('</g></svg>')
Path('results/search.svg').write_text('\n'.join(svg)+'\n')
