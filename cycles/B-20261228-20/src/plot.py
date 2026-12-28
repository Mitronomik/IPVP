"""Generate an accessible SVG from the fixed summary tables."""
import csv,sys
from pathlib import Path
from html import escape
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('results')
def table(filename):
    with open(root/(filename+'.csv')) as f:
        return [r for r in csv.DictReader(f) if r['group']=='main16']
metric={r['metric']:float(r['mean']) for r in table('means')}
delay={(r['model'],int(r['steps'])):float(r['two']) for r in table('variable_means')}
rules={r['rule']:float(r['exact']) for r in table('methods') if r['panel']=='main'}
ink='#192e43'
gray='#4a6074'
green='#007567'
red='#a23b25'
blue='#335ca8'
grid='#d9e3ea'
def pct(x):
    return f'{x*100:.1f}'.replace('.',',')+'%'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="760" viewBox="0 0 1180 760" role="img" aria-labelledby="title description">',
     '<title id="title">Решение о проверке и влияние задержки на память</title>',
     '<desc id="description">На основной панели доля платных проб выросла с 0,32 до 95,31 процента при неопределённости. На новых данных сравниваются две стратегии обучения на пяти задержках.</desc>',
     '<rect width="1180" height="760" fill="#f7fafb"/><g font-family="DejaVu Sans, sans-serif">']
def text(x,y,s,size=16,c=ink,bold=False,align='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{c}" font-weight="{700 if bold else 400}">{escape(s)}</text>')
def line(x,y,end,v,c,w=1):
    svg.append(f'<path d="M{x} {y} L{end} {v}" stroke="{c}" stroke-width="{w}" fill="none"/>')
def rect(x,y,w,h,c):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{c}"/>')
text(42,43,'ИПВП   /   20  +  20V                                      13 основных сетей   ·   192 пары на сеть',16,gray,True)
text(40,98,'Когда сеть проверяет вывод и как долго помнит две версии',30,ink,True)
line(42,125,1138,125,grid)
text(43,173,'Решение потратить одну пробу',21,ink,True)
text(43,203,'Основная серия, доля покупок',16,gray)
for i,(label,k,col) in enumerate([('Две версии согласуются с экраном','buy',green),('Мир стабилен','buy_stable',gray),
                                 ('Уже есть бесплатная копия экрана','buy_copy',green),('Уже есть независимая подсказка','buy_hint',blue),
                                 ('Независимый путь отсутствует','buy_unavailable',gray)]):
    yy=254+69*i
    text(43,yy,label,16)
    text(521,yy,pct(metric[k]),17,col,True,'end')
    rect(43,yy+11,478,13,'#e1e9ee')
    rect(43,yy+11,478*metric[k],13,col)
line(560,154,560,575,grid)
text(602,173,'Обе версии в прогнозе до проверки',21,ink,True)
text(602,203,'Новые парные сцены, доля успешных пар',16,gray)
for i,(label,col,x) in enumerate([('Пауза 4 при обучении',red,602),('Пауза 0–8',green,895)]):
    rect(x,233,16,15,col)
    text(x+24,246,label,15,col,True)
for v in [0,.25,.5,.75,1]:
    y=520-216*v
    line(655,y,1130,y,grid)
    text(645,y+5,f'{v*100:.0f}%',14,gray,False,'end')
for j,n in enumerate([0,4,8,16,32]):
    x=704+94*j
    for i,(tag,col) in enumerate([('fixed',red),('variable',green)]):
        h=delay[tag,n]*216
        xx=x-35+38*i
        rect(xx,520-h,32,h,col)
        text(xx+16,512-h,str(int(round(100*delay[tag,n]))),14,col,True,'middle')
    text(x,545,str(n),16,ink,True,'middle')
text(893,578,'Число посторонних сообщений до ответа',16,gray,False,'middle')
line(42,614,1138,614,grid)
text(42,654,'Точность полного состояния мира после одной возможности проверки',19,ink,True)
for x,name,key in [(42,'Повтор экрана','repeat'),(410,'Случайная проба','random'),(770,'Выбор сети','net')]:
    text(x,711,pct(rules[key]),29,green if key=='net' else ink,True)
    text(x+121,709,name,17,gray)
svg.append('</g></svg>')
(root/'memory.svg').write_text('\n'.join(svg)+'\n')
