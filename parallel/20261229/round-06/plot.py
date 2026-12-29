"""Descriptive event study of paid source choices, aligned on the hidden swap."""
from pathlib import Path
import sys
import numpy as np


def curves(root):
    series = []
    bins = range(-64, 80, 8)
    for seed in range(860601, 860614):
        with np.load(Path(root)/'results'/f'events_{seed}.npz', allow_pickle=False) as z:
            paid = z['buy'].astype(bool)
            dt = np.arange(192)[None, :] - z['S'][:, None]
            action, start = z['action'], z['start'][:, None]
        assert dt[:, 0].max() <= -64 and dt[:, -1].min() >= 79
        line = []
        for swap, policy in [(0, 0), (1, 5), (1, 0)]:
            role = start ^ ((dt >= 0) & bool(swap))
            chosen = action[swap, policy] % 2 == role
            line.append([chosen[paid & (dt >= i) & (dt < i+8)].mean() for i in bins])
        series.append(line)
    a = np.array(series)
    assert a.shape == (13, 3, 18) and np.isfinite(a).all()
    np.testing.assert_array_equal(a[:, 0, :8], a[:, 2, :8])
    return a.mean(0)


def render(values):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="510" viewBox="0 0 1000 510">',
           '<title>Выбор источника с независимыми ошибками среди оплаченных проверок</title>',
           '<desc>В момент смены адресов доля выбора резко падает и затем восстанавливается. Без смены она остаётся высокой.</desc>',
           '<rect width="1000" height="510" fill="#ffffff"/>',
           '<g font-family="Arial, sans-serif" fill="#16293a">']
    def text(x, y, msg, size=16, anchor='start', extra=''):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" {extra}>{msg}</text>')
    def line(x1, y1, x2, y2, color, w=1, dash=''):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}" {dash}/>')
    text(32, 38, 'Как сеть возвращается к нужному источнику', 27, extra='font-weight="bold"')
    text(32, 68, 'Доля выбора датчика I среди оплаченных проверок, среднее по 13 обучениям', 18)
    palette = ['#56647e','#b65b0f','#00756d']
    for i, (x, label) in enumerate([(32,'Сеть без смены'), (314,'Правило при смене'), (640,'Сеть при смене')]):
        line(x,101,x+42,101,palette[i],4,'stroke-dasharray="7 4"' if i==0 else '')
        text(x+53,107,label,17)
    for p in (0,25,50,75,100):
        y = 414-p*2.7
        line(86,y,950,y,'#ced8e1')
        text(74,y+6,str(p)+'%',16,'end')
    for s in range(-64,81,16):
        x=86+(s+64)*6
        line(x,415,x,421,'#56647e')
        text(x,444,f'{s:+}' if s else '0',16,'middle')
    line(470,129,470,414,'#7a344e',2,'stroke-dasharray="5 6"')
    text(459,275,'Смена адресов',16,'end','fill="#7a344e"')
    for i,row in enumerate(values):
        points=' '.join(f'{86+(j+b)*48},{414-v*270:.2f}' for j,v in enumerate(row) for b in (0,1))
        dash = 'stroke-dasharray="7 4"' if i==0 else ''
        out.append(f'<polyline points="{points}" stroke="{palette[i]}" stroke-width="3.5" fill="none" {dash}/>')
    text(518,482,'Шаги относительно смены адресов. Одна ступень охватывает восемь шагов.',17,'middle')
    return '\n'.join(out+['</g></svg>'])+'\n'


if __name__ == '__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 plot.py TEMPORAL > recovery.svg')
    print(render(curves(sys.argv[1])), end='')
