"""Reproducible plot of the conditional six-pulse test. Read only the extra trajectory table."""
from pathlib import Path
import csv
rows={r['stage']:r for r in csv.DictReader(open('results/extra-trajectory.csv')) if r['role']=='agent' and int(r['step'])>=2100}
parts=['''<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="552" viewBox="0 0 1000 552" role="img">
<title>На каком шаге сеть ошибается при проверке нового механизма</title>
<desc>Доля правильных префиксов после шести шагов составляет 0 процентов без обучения, 23 процента при обучении со случайными действиями и 40,4 процента без случайных подмен.</desc>
<rect width="1000" height="552" fill="#f7fafb" rx="14"/>
<g font-family="DejaVu Sans,Arial,sans-serif" fill="#172f40">
<text x="38" y="46" font-weight="bold" font-size="25">На каком шаге сеть ошибается</text>
<text x="38" y="78" font-size="16">Доля последовательностей без единой ошибки к указанному шагу, 10 сетей × 53 задания</text>''']
def x(i):return 98+149*(i-1)
def y(a):return 454-284*a
for tick in range(0,101,25):
    yy=y(tick/100)
    parts.append(f'<path d="M92 {yy} H866" stroke="#d3dfe4"/><text x="78" y="{yy+5}" font-size="15" text-anchor="end">{tick}%</text>')
for i in range(1,7):
    parts.append(f'<text x="{x(i)}" y="480" font-size="16" text-anchor="middle">{i}</text>')
parts.append('<rect x="470.5" y="149" width="396" height="305" fill="#526b96" opacity=".045"/><path d="M470.5 149 V454" stroke="#68809f" stroke-dasharray="4 5"/><text x="481" y="150" font-size="14" fill="#526b96">Дальше, чем при обучении</text>')
for stage,color,label,left in [('initial','#7b5374','Сразу после смены',38),('changed','#b44d1e','Со случайными подменами',282),('greedy','#006760','Без подмен после смены',610)]:
    vals=[float(rows[stage]['survive'+str(i)]) for i in range(1,7)]
    pts=' '.join(f'{x(i+1)},{y(v)}' for i,v in enumerate(vals))
    parts.append(f'<path d="M{left} 112 h26" stroke="{color}" stroke-width="4"/><text x="{left+36}" y="118" font-size="16" fill="{color}">{label}</text>')
    parts.append(f'<polyline points="{pts}" stroke-width="4" fill="none" stroke="{color}"/>')
    for i,v in enumerate(vals):
        parts.append(f'<circle cx="{x(i+1)}" cy="{y(v)}" r="5" fill="{color}" stroke="#f7fafb" stroke-width="1.5"/>')
    percent=('%g'%round(vals[-1]*100,1)).replace('.',',')
    parts.append(f'<text x="864" y="{y(vals[-1])+6}" font-size="19" font-weight="bold" fill="{color}">{percent}%</text>')
parts.append('''<text x="470" y="519" text-anchor="middle" font-size="17">Номер нажатия после запроса проверки</text></g></svg>''')
Path('results/transfer.svg').write_text('\n'.join(parts)+'\n')
