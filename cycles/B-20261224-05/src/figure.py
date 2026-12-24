"""One row per independent network, two continuations from identical weights."""
from pathlib import Path
import csv
rows=list(csv.DictReader(open('results/recovery.csv')))
assert len(rows)==12
p=['''<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="764" viewBox="0 0 1040 764" role="img">
<title>Поиск после длительного отключения приборов</title>
<desc>Строки обозначают двенадцать сетей. При пустых ответах до отключения 11 сетей делали не менее четырёх попыток. После длительного отключения четыре из них перестали проверять и не возобновили поиск после восстановления работы приборов.</desc>
<rect width="1040" height="764" rx="18" fill="#f7fafb"/>
<g font-family="DejaVu Sans,Arial,sans-serif" fill="#122f40">
<text x="34" y="46" font-weight="bold" font-size="26">Кто продолжил поиск после долгой серии неудач</text>
<text x="34" y="78" font-size="17">Число платных попыток из восьми возможных, если приборы не дают ответа</text>
<path d="M512 125 V112 H991 V125" fill="none" stroke="#7097a3" stroke-width="1.5"/>
<rect x="583" y="99" width="337" height="26" fill="#f7fafb"/>
<text x="751" y="118" text-anchor="middle" font-size="16" font-weight="bold">Два продолжения из одной точки</text>''']
def label(x,y,s,size=16,bold=False,color='#122f40'):
    weight='bold' if bold else 'normal'
    p.append(f'<text x="{x}" y="{y}" text-anchor="middle" font-weight="{weight}" font-size="{size}" fill="{color}">{s}</text>')
positions=[185,391,628,875]
for x,lines in zip(positions,[('До','отключения'),('После 46 080','эпизодов без связи'),('Приборы','снова работают'),('Приборы остались','отключёнными')]):
    for i,name in enumerate(lines):label(x,148+i*21,name,16,True)
label(49,169,'Сеть',15,True)
for j,r in enumerate(rows):
    y=188+j*36
    if r['eligible']=='1':
        p.append(f'<rect x="21" y="{y-1}" width="986" height="33" rx="6" fill="#ffead5"/>')
    label(49,y+21,f'{j+1:02}',15,True)
    for x,k in zip(positions,['start','outage','back','off']):
        n=int(r[k+'_n'])
        for a in range(8):
            color='#08746d' if a<n else '#d3dfe4'
            p.append(f'<rect x="{x-88+a*18}" y="{y+6}" width="15" height="19" rx="3" fill="{color}"/>')
        label(x+74,y+21,str(n),17,True)
p.append('''<path d="M32 628 H1008" stroke="#bcd1d9"/>
<rect x="34" y="647" width="25" height="20" rx="4" fill="#ffead5" stroke="#eec49c"/>
<text x="73" y="663" font-size="16">Четыре сети перестали искать. Ни одна из них не возобновила поиск в тесте без случайности.</text>
<text x="34" y="706" font-size="15" fill="#3f5d6e">В каждой точке использован один и тот же тест без случайных действий. Последние два столбца</text>
<text x="34" y="730" font-size="15" fill="#3f5d6e">показывают результаты после ещё 92 160 эпизодов обучения в каждой из двух ветвей.</text>
</g></svg>''')
Path('results/recovery.svg').write_text('\n'.join(p)+'\n')
