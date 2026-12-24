"""Generate two panels directly from the archived means."""
import csv
from pathlib import Path
def data(path):
    with open(path) as f:return list(csv.DictReader(f))
a=data('results/main-behavior-summary.csv')
b=data('update/results/summary.csv')
def trust(k,history):
    return float(next(r['mean'] for r in a if r['task']=='old' and r['history']==history and r['level']==k and r['metric']=='trust'))
def series(k):
    return [(int(r['events']),float(r['mean'])) for r in b if r['regime']=='reverse' and r['metric']==k]
def pct(v):return f'{100*v:.2f}%'.replace('.',',')
ink='#142c40';grey='#52647a';blue='#225fa4';green='#007567';red='#b24d18';purple='#7555a8'
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="836" viewBox="0 0 1120 836" role="img">',
'<title>Доверие к прогнозам после прошлых ошибок и точность при смене условий</title>',
'<rect width="1120" height="836" fill="#fafbfc"/><g font-family="DejaVu Sans, sans-serif">']
def label(x,y,msg,size=15,c=ink,bold=400,anchor='start'):
    out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{c}" font-weight="{bold}" font-size="{size}">{msg}</text>')
def bar(x,y,w,h,c):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="2"/>')
def line(x,y,x1,y1,color,dash='none'):
    out.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="1.3" stroke-dasharray="{dash}"/>')
label(35,42,'Как прошлые ошибки меняют доверие к текущему прогнозу',26,ink,700)
label(35,76,'Вероятность, которую сеть даёт исходному ответу до дополнительной проверки. Среднее по 16 моделям.',16,grey)
for x,name,color in [(38,'Ошибки в самых уверенных ответах',red),(562,'Ошибки в умеренно уверенных ответах',blue)]:
    bar(x,104,16,16,color);label(x+25,118,name,16,color,700)
for j,(key,title) in enumerate([('high','Высокая уверенность'),('moderate','Умеренная уверенность')]):
    y=154+88*j
    label(37,y+34,title,17,ink,700)
    for k,(h,c) in enumerate([('H',red),('M',blue)]):
        v=trust(key,h);yy=y+32*k
        bar(300,yy,665,24,'#e1e9ee')
        bar(300,yy,665*v,24,c);label(313+665*v,yy+18,pct(v),16,c,700)
line(35,328,1080,328,'#c7d7e0')
label(35,372,'Сколько новых наблюдений нужно, чтобы изменить решение',25,ink,700)
label(35,405,'Ожидаемая точность на изображениях, когда надёжный и ненадёжный уровни поменялись местами.',16,grey)
for x,name,color in [(47,'Нейросеть',blue),(321,'Счётчик за всю историю',purple),(683,'Счётчик за 24 последних события',green)]:
    bar(x,429,16,16,color);label(x+25,443,name,15,color,700)
X=lambda t:95+970*t/64
Y=lambda v:732-255*(v-.60)/.30
for tick in range(60,91,5):
    y=Y(tick/100)
    line(95,y,1065,y,'#7491aa' if tick==80 else '#d3dee6','5 4' if tick==80 else 'none')
    label(78,y+5,f'{tick}%',14,grey,400,'end')
for j,v in series('learned'):label(X(j),757,str(j),14,grey,400,'middle')
line(X(24),474,X(24),732,'#9aaaba','3 4')
for k,c,offset in [('cumulative',purple,23),('rolling',green,-10),('learned',blue,-21)]:
    values=series(k)
    pts=' '.join(f'{X(j):.2f},{Y(v):.2f}' for j,v in values)
    out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="3.3" stroke-linejoin="round"/>')
    for j,v in values:
        out.append(f'<circle cx="{X(j)}" cy="{Y(v)}" r="4.3" fill="{c}"/>')
        if j==24:label(X(j)+8,Y(v)+offset,pct(v),15,c,700)
label(36,799,'По горизонтали указано число известных исходов. Пунктир показывает точность второго прибора, 80%.',16,grey)
out.append('</g></svg>')
Path('results/trust.svg').write_text('\n'.join(out)+'\n')
