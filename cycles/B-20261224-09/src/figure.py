"""SVG from stored scores. Series L uses separate test worlds."""
import csv
from pathlib import Path
def data(path):
    with open(path) as f:return list(csv.DictReader(f))
a=data('results/main-delay-summary.csv')
b=data('long/results/delay-summary.csv')
def curve(rows,condition):
    return [float(r['mean']) for r in rows if r.get('condition','base')==condition and r['arm']=='free' and r['metric']=='joint']
def pct(v):return f'{100*v:.1f}%'.replace('.',',')
ink='#142c40';grey='#52647a';blue='#225fa4';green='#007567';red='#b24d18'
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="784" viewBox="0 0 1110 784" role="img">',
'<title>Сохранение правильного прогноза в двух мирах и проверка уверенного ответа</title>',
'<rect width="1110" height="784" fill="#fafbfc"/><g font-family="DejaVu Sans, sans-serif">']
def label(x,y,msg,size=15,c=ink,bold=400,anchor='start'):
    out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{c}" font-weight="{bold}" font-size="{size}">{msg}</text>')
def bar(x,y,w,h,c):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="2"/>')
label(35,42,'Сколько проверенных знаний сохраняется после перерыва',26,ink,700)
label(35,75,'Доля пар, где сеть верно предсказала исход в обоих мирах. Среднее по 16 исходным моделям.',17,grey)
for x,name,color in [(45,'Основной опыт',blue),(346,'L · проверка на шагах 1–8',red),(704,'L · проверка на шагах 41–48',green)]:
    bar(x,102,16,16,color);label(x+25,116,name,16,color,700)
for t in range(0,101,25):
    y=392-t*2.35
    label(76,y+4,f'{t}%',14,grey,400,'end');bar(87,y,987,1,'#d1dce4')
for j,(vals,color) in enumerate([(curve(a,'base'),blue),(curve(b,'early'),red),(curve(b,'late'),green)]):
    assert len(vals)==5
    for i,v in enumerate(vals):
        x=107+197*i+j*54
        bar(x,392-235*v,47,235*v,color)
        label(x+23,384-235*v,pct(v),13,color,700,'middle')
for i,name in enumerate(['Сразу','8','64','256','1024']):label(184+197*i,419,name,16,ink,700,'middle')
label(37,453,'Число отвлекающих событий. В серии L две копии каждой сети обучались на одних и тех же данных.',16,grey)
bar(36,478,1035,1,'#c7d7e0')
label(35,519,'Если исходный прогноз был ошибочным',25,ink,700)
label(35,550,'Доля ошибок, которые сеть исправила сразу после двух решающих показаний',16,grey)
rows=data('certainty/results/summary.csv')
for i,(k,name,c) in enumerate([('weak','Уверенность 78,7%',blue),('strong','Уверенность 99,7%',red)]):
    v=next(float(r['mean']) for r in rows if r['prior']==k and r['trace']=='weak/oracle' and r['metric']=='mistaken_history')
    y=580+i*55
    label(37,y+21,name,17,c,700);bar(278,y,684,29,'#e1e9ee');bar(278,y,684*v,29,c)
    label(984,y+21,f'{100*v:.2f}%'.replace('.',','),17,c,700)
label(37,708,'Обе копии видели одни и те же показания. Различалась только надёжность исходных сообщений.',16,grey)
label(37,747,'ИПВП   /   B-20261224-09     •     Основной опыт и две дополнительные проверки',14,grey)
out.append('</g></svg>')
Path('results/retention.svg').write_text('\n'.join(out)+'\n')
