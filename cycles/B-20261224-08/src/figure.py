"""Generate the report figure from the actual group means."""
from pathlib import Path
import csv
def rows(file):
    with open(file) as f:return list(csv.DictReader(f))
main=rows('results/timeline-means.csv')
late=rows('link/rescue/results/means.csv')
img=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="780" viewBox="0 0 1060 780" role="img">',
'<title>Одинаковое противоречие, разные выводы. Исправление ошибочного обобщения.</title>',
'<rect width="1060" height="780" fill="#fafbfc"/><g font-family="DejaVu Sans, sans-serif">']
ink='#183047';gray='#475d71';green='#007468';orange='#ad430a';purple='#6542a2'
def label(x,y,v,size=15,color=ink,weight=400,anchor='start'):
    img.append(f'<text x="{x}" y="{y}" font-weight="{weight}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{v}</text>')
def line(x,y,x1,y1,color,dash=''):
    img.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="1.4" stroke-dasharray="{dash or "none"}"/>')
def graph(y0,xlabels,lines):
    X=lambda i:92+660*i/(len(xlabels)-1)
    Y=lambda v:y0+195*(1-v)
    for v in (0,.25,.5,.75,1):
        label(76,Y(v)+5,f'{round(v*100)}%',14,gray,anchor='end')
        line(92,Y(v),752,Y(v),'#ced9e1' if v!=.5 else '#94a8b7')
    for i,x in enumerate(xlabels):label(X(i),y0+220,x,14,gray,anchor='middle')
    for name,color,series,offset in lines:
        assert len(series)==len(xlabels)
        points=' '.join(f'{X(i):.1f},{Y(v):.1f}' for i,v in enumerate(series))
        img.append(f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="3.6" stroke-linejoin="round"/>')
        for i,v in enumerate(series):img.append(f'<circle cx="{X(i)}" cy="{Y(v)}" r="4.3" fill="{color}"/>')
        val=series[-1];tag=f'{100*val:.1f}%'.replace('.',',')
        label(774,Y(val)+offset+5,name+'  '+tag,15,color,700)
label(35,42,'Одно противоречие, два исхода',27,ink,700)
label(35,73,'Вероятность старого ответа для другого предмета того же типа. Среднее по 16 сетям.',17,gray)
graph(102,['до','факт*']+[str(i) for i in range(1,13)],[(name,c,[float(d['p_old']) for d in main if d['arm']==a],0)
      for a,c,name in [('fault',green,'Разовый сбой'),('change',orange,'Новое правило')]])
label(35,355,'* Первое показание одинаково. Далее сеть сама выбирает, что проверить на каждом ходу.',16,gray)
line(35,378,1025,378,'#d7e1e7')
label(35,422,'Исправление лишнего обобщения',26,ink,700)
label(35,453,'Доля миров с верными прогнозами сразу для B и C после открытия приборов. 16 пар сетей.',17,gray)
graph(482,[str(i) for i in range(9)],[(name,c,[float(d['both']) for d in late if d['arm']==a],0)
      for a,c,name in [('uniform',purple,'Случайный выбор'),('free',green,'Выбор сети'),('closed',orange,'Приборы закрыты')]])
label(35,744,'0 означает конец предыдущей серии. Ходы 1–8 проходят с теми же весами и накопленной памятью.',16,gray)
img.append('</g></svg>')
Path('results/revision.svg').write_text('\n'.join(img)+'\n')
