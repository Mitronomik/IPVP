"""Generate a repository-native SVG from verified D3 aggregates."""
from pathlib import Path
import csv
rows=[a for a in csv.DictReader(open('results/twin-averages.csv')) if a['role']=='active' and a['rule']=='chosen']
assert len(rows)==5
parts=['''<svg xmlns="http://www.w3.org/2000/svg" width="960" height="486" viewBox="0 0 960 486" role="img" aria-labelledby="title description">
<title id="title">Когда сеть доверяет отключённой кнопке</title>
<desc id="description">При росте доли независимой имитации от нуля до ста процентов доверие к отключённому каналу растёт с 15 до 85 процентов. Доверие к действующему каналу остаётся равным 85 процентам.</desc>
<rect width="960" height="486" fill="#f7fafb" rx="14"/>
<g font-family="DejaVu Sans, Arial, sans-serif" fill="#152939">
<text x="40" y="46" font-weight="bold" font-size="24">Когда сеть доверяет отключённой кнопке</text>
<text x="40" y="78" font-size="16">Доля эпизодов, в которых сеть выбрала свой канал вместо резерва</text>''']
def x(d):return 98+750*(1-float(d['c']))
def y(v):return 390-260*float(v)
for t in range(0,101,25):
    yy=y(t/100)
    parts.append(f'<path d="M92 {yy} H866" stroke="#d3dfe4"/><text x="77" y="{yy+5}" font-size="14" text-anchor="end">{t}%</text>')
for d in rows:
    xx=x(d);val=round(100*(1-float(d['c'])))
    parts.append(f'<text x="{xx}" y="419" font-size="16" text-anchor="middle">{val}%</text>')
for field,color,label,pos in [('self_controlled','#00655f','Кнопка работает',40),('self_external','#ae421a','Кнопка отключена',289)]:
    points=' '.join(f'{x(d)},{y(d[field])}' for d in rows)
    parts.append(f'<path d="M{pos} 106 h26" stroke="{color}" stroke-width="4"/><text x="{pos+36}" y="111" font-size="16" fill="{color}">{label}</text>')
    parts.append(f'<polyline points="{points}" stroke-width="4" fill="none" stroke="{color}"/>')
    for i,d in enumerate(rows):
        xx=x(d);yy=y(d[field]);v=('%g'%(round(100*float(d[field]),2))).replace('.',',')
        parts.append(f'<circle cx="{xx}" cy="{yy}" r="6" fill="{color}" stroke="#f7fafb" stroke-width="2"/>')
        if field=='self_external' and i!=4:
            parts.append(f'<text x="{xx}" y="{yy+27 if i==0 else yy-15}" text-anchor="middle" fill="{color}" font-size="16" font-weight="bold">{v}%</text>')
parts.append('''<text x="870" y="174" font-size="18" font-weight="bold">85%</text>
<text x="480" y="461" text-anchor="middle" font-size="16">Как часто внешний автомат сам воспроизводит привычную команду сети</text>
</g></svg>''')
Path('results/twin.svg').write_text('\n'.join(parts)+'\n')
