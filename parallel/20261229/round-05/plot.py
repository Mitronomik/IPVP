"""Plot three pre-specified windows, with no interpolation across the gaps."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
s = json.loads((root/'summary.json').read_text())['D-temporal-05']['estimates']
ink, mute = '#132e43', '#486476'
colors = ['#006b63','#a44818','#45618e']
g = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="548" viewBox="0 0 1060 548" role="img" aria-labelledby="heading desc">',
     '<title id="heading">D-temporal-05. Скрытая смена ролей двух источников</title>',
     '<desc id="desc">Доля выбора независимого источника снижается после смены и восстанавливается к концу. У тех же траекторий без смены падения нет.</desc>',
     '<rect width="1060" height="548" rx="14" fill="#f7fafb"/>',
     '<g font-family="DejaVu Sans, Arial, sans-serif">']


def text(x, y, string, size=17, fill=ink, bold=False, anchor='start'):
    weight = 700 if bold else 400
    g.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{fill}">{string}</text>')


def line(x, y, u, v, color, w=1):
    g.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{w}"/>')


def dot(x, y, color):
    g.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}" stroke="#f7fafb" stroke-width="1"/>')


text(37, 45, 'Как часто сеть выбирала независимый источник?', 27, ink, True)
text(37, 78, 'D-temporal-05   ·   Доля среди оплаченных проверок, среднее по 13 обучениям', 17, mute)
for x, color, name in zip([43,305,622], colors,
                          ['Сеть со сменой ролей','Сеть без смены ролей','Правило расхождений со сменой']):
    dot(x, 115, color)
    text(x+13, 121, name, 16, color, True)
for k in range(0, 101, 25):
    x = 299 + k*6
    line(x, 164, x, 459, '#c2d1da')
    text(x, 152, str(k)+'%', 15, mute, anchor='middle')
for j, (name, subtitle, suffix) in enumerate([('Перед сменой','48 шагов','before'),
                                               ('Сразу после','16 шагов','early'),
                                               ('В конце','48 шагов','late')]):
    y = 208+102*j
    text(37, y-2, name, 18, ink, True)
    text(37, y+21, subtitle, 16, mute)
    if j != 2:
        line(36, y+51, 1024, y+51, '#d6e0e6')
    for i, (prefix, color) in enumerate(zip(['change_net_', 'stable_net_', 'change_disagree_'], colors)):
        row = s[prefix+suffix]
        lo, mean, hi = [299+600*row[k] for k in ('low', 'mean', 'high')]
        yy = y-28+28*i
        line(lo, yy, hi, yy, color, 3)
        for x in (lo, hi):
            line(x, yy-5, x, yy+5, color, 2)
        dot(mean, yy, color)
        text(1012, yy+6, f"{100*row['mean']:.2f}%".replace('.', ','), 18, color, True, 'end')

text(37, 492, 'Отрезки показывают отдельные 95% интервалы. В контроле использованы те же окна.', 16, mute)
text(37, 519, 'Правило предпочитает источник, который чаще расходился с ответом памяти.', 16, mute)
g.append('</g></svg>')
(root/'recovery.svg').write_text('\n'.join(g)+'\n')
