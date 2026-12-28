"""Generate one self-contained graphic from the CSV summaries."""
import sys,csv
from pathlib import Path
from html import escape
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('results')
def records(name):
    with open(root/(name+'.csv')) as f:
        return [r for r in csv.DictReader(f) if r['group']=='main16']
repeat={(int(r['pairs']),r['metric']):float(r['mean']) for r in records('repeat_means')}
scores={r['metric']:float(r['mean']) for r in records('natural_means')}
counts={int(r['pairs']):r['k'] for r in records('repeat_rates') if r['metric']=='all_pass'}
ink='#162f40'
gray='#466072'
green='#00725e'
blue='#3555a2'
red='#b74229'
grid='#d4e0e7'
def pct(x):
    return f'{100*x:.1f}'.replace('.',',')+'%'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="754" viewBox="0 0 1180 754" role="img" aria-labelledby="title desc">',
     '<title id="title">Распознавание общей причины в 21R и 21S</title>',
     '<desc id="desc">Повторы снижают частоту ложных связей. В задаче различения реального общего сбоя и общего управления синхронные наблюдения информативнее перемешанных.</desc>',
     '<rect width="1180" height="754" fill="#f7fafb"/><g font-family="DejaVu Sans, sans-serif">']
def txt(x,y,s,size=16,c=ink,bold=False,align='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{c}" font-weight="{700 if bold else 400}">{escape(s)}</text>')
def line(x,y,x2,y2,c,w=1):
    svg.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{c}" stroke-width="{w}" fill="none"/>')
def rect(x,y,w,h,c):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{c}"/>')
txt(42,40,'ИПВП   /   21R  +  21S                      13 основных сетей   ·   256 установок на сеть в каждой серии',16,gray,True)
txt(40,92,'Сеть находит нужную кнопку раньше, чем всю группу',32,ink,True)
line(42,122,1138,122,grid)
txt(42,166,'21R   /   Больше повторов на каждую кнопку',20,ink,True)
for x,name,c in [(42,'Группа найдена целиком',green),(314,'Ложная связь',red),(481,'Ответ верен',blue)]:
    rect(x,198,13,13,c)
    txt(x+21,210,name,15,c,True)
for value in [0,.25,.5,.75,1]:
    y=508-260*value
    line(98,y,608,y,grid)
    txt(89,y+5,f'{100*value:.0f}%',14,gray,False,'end')
for j,n in enumerate([6,12,24,48]):
    x=165+125*j
    for i,(tag,c) in enumerate([('group_exact',green),('false_alarm',red),('accuracy',blue)]):
        h=repeat[n,tag]*260
        left=x-47+33*i
        rect(left,508-h,27,h,c)
        txt(left+13.5,502-h,str(int(round(h/2.6))),14,c,True,'middle')
    txt(x,536,str(n),17,ink,True,'middle')
    txt(x,574,counts[n]+' из 13',15,gray,True,'middle')
txt(352,608,'В нижней строке – сколько сетей прошли все критерии',15,gray,False,'middle')
line(638,149,638,613,grid)
txt(666,166,'21S   /   Что меняют обычные наблюдения',19,ink,True)
txt(666,208,'Одна кнопка управляет тремя датчиками.',16,gray)
txt(666,234,'Общий сбой или независимые ошибки?',16,gray)
for i,(k,name,c) in enumerate([('accuracy','Сеть, исходные показания',green),
                               ('scrambled','После перемешивания',red),
                               ('rule','Простое правило согласия',gray)]):
    y=288+i*88
    txt(666,y,name,16)
    txt(1137,y,pct(scores[k]),19,c,True,'end')
    rect(666,y+14,471,18,'#e1eaf0')
    rect(666,y+14,471*scores[k],18,c)
txt(666,553,'Перемешивание сохраняет частоту ответов',16,gray)
txt(666,578,'каждого датчика и разрушает их связь',16,gray)
txt(666,603,'с показаниями остальных на том же объекте.',16,gray)
line(42,636,1138,636,grid)
txt(42,682,'21S   /   Верно определены и механизм сбоя, и состояние нового объекта',19,ink,True)
txt(1137,686,pct(scores['joint']),31,green,True,'end')
txt(42,721,'Причину оценивали по 32 объектам до вмешательства. Итоговый ответ проверяли на 16 других объектах.',16,gray)
svg.append('</g></svg>')
(root/'evidence.svg').write_text('\n'.join(svg)+'\n')
