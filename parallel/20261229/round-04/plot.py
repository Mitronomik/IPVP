"""Generate the figure from summary.json using only the standard library."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
s = json.loads((root/'summary.json').read_text())['D-temporal-04']['estimates']
ink, mute, teal, ochre = '#142f43', '#496076', '#00776a', '#a65313'
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="510" viewBox="0 0 1040 510" role="img" aria-labelledby="heading desc">',
       '<title id="heading">D-temporal-04. Частота покупки независимой проверки</title>',
       '<desc id="desc">Сеть и байесовский ориентир чаще запрашивают проверку при ошибочном согласии. При верном согласии сеть чаще тратит ресурс, чем ориентир.</desc>',
       '<rect width="1040" height="510" rx="14" fill="#f7fafb"/>',
       '<g font-family="DejaVu Sans, Arial, sans-serif">']


def label(x, y, text, size=17, fill=ink, bold=False, anchor='start'):
    weight = 700 if bold else 400
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{fill}">{text}</text>')


def line(x, y, x1, y1, color, width=1):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="{width}"/>')


def dot(x, y, color):
    svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}" stroke="#f7fafb" stroke-width="1"/>')


label(36, 46, 'Когда два совета совпали, как часто агент платил за проверку?', 25, ink, True)
label(36, 81, 'D-temporal-04   ·   122 435 совпадений   ·   цена проверки 0,15', 17, mute)
for x, color, name in [(43, teal, 'Обученная сеть'), (297, ochre, 'Байесовский ориентир с полной историей')]:
    dot(x, 118, color)
    label(x+16, 124, name, 17, color, True)

for k in range(0, 81, 20):
    x = 340 + 7*k
    line(x, 161, x, 415, '#d6e0e6')
    label(x, 154, str(k)+'%', 15, mute, anchor='middle')
for j, (name, key) in enumerate([('Оба совета ошибочны', 'false_request'),
                                ('Оба совета верны', 'true_request'),
                                ('Все совпадения', 'agree_rate')]):
    y = 201+87*j
    label(36, y+5, name, 18, ink, j == 2)
    if j != 2:
        line(36, y+43, 1003, y+43, '#d6e0e6')
    for i, (policy, color) in enumerate([('net', teal), ('bayes', ochre)]):
        row = s[policy+'_'+key]
        lo, mean, hi = [340+700*row[k] for k in ('low', 'mean', 'high')]
        yy = y-14+28*i
        line(lo, yy, hi, yy, color, 3)
        for x in (lo, hi):
            line(x, yy-5, x, yy+5, color, 2)
        dot(mean, yy, color)
        label(998, yy+6, f"{100*row['mean']:.2f}%".replace('.', ','), 18, color, True, 'end')

label(36, 456, 'Точки показывают среднее по 13 обучениям. Отрезки показывают 95% интервалы.', 16, mute)
label(36, 483, 'Верность совета известна только при оценке. При выборе агент её не видит.', 16, mute)
svg.append('</g></svg>')
(root/'requests.svg').write_text('\n'.join(svg)+'\n')
