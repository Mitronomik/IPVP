"""One fixed permutation, all 13 paired lines. No model selection."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import pandas as pd

root = Path(__file__).resolve().parents[1]
colors = ['#17677a', '#f4b542', '#d03c49', '#dfe5ec']
labels = ['Решение', 'Проверка', 'Обе роли', 'Свободно']
fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
fig.subplots_adjust(left=.085, right=.985, bottom=.19, top=.69, wspace=.07)
fig.text(.025, .925, 'Как сети распределили 32 пробы', fontsize=21, weight='bold', color='#102f44')
fig.text(.025, .86, 'Каждая строка показывает одну из 13 линий. Столбцы идут в порядке проб после перемешивания.', fontsize=12)
fig.legend(handles=[Patch(color=c, label=l) for c,l in zip(colors,labels)],
           ncol=4, loc='upper right', bbox_to_anchor=(.99,.98), frameon=False, fontsize=11)
seeds = None
for ax, directory, title in zip(axes, ['', 'A', 'B'],
        ['№ 53   Полное решение', '№ 53А   Выбранная часть', '№ 53Б   Обе цели']):
    data = root/directory/'results'
    rows = pd.read_csv(data/'roles.csv').query("panel=='main16' and m==32").sort_values('seed')
    passed = pd.read_csv(data/'gates.csv').query("panel=='main16'").passed.sum()
    if seeds is None:
        seeds = rows.seed.tolist()
    assert rows.seed.tolist() == seeds and len(seeds) == 13
    matrix = [['DV*X'.index(c) for c in r] for r in rows.route]
    ax.imshow(matrix, cmap=ListedColormap(colors), vmin=0, vmax=3, aspect='auto', interpolation='nearest')
    ax.set_xticks([0,7,15,23,31], [1,8,16,24,32])
    ax.set_yticks(range(13), seeds)
    ax.tick_params(length=0, pad=6, labelsize=10, colors='#364961')
    ax.spines[:].set_visible(False)
    for y in range(1,13):
        ax.axhline(y-.5, color='white', lw=1.2)
    for x in range(1,32):
        ax.axvline(x-.5, color='white', lw=.45, alpha=.55)
    ax.set_title(title, fontsize=14, loc='left', pad=12, weight='bold', color='#102f44')
    count = (rows.shared==0).sum()
    ax.text(0, -.26, f'Без пересечения {count}/13    ·    Строгий зачёт {passed}/13',
            transform=ax.transAxes, fontsize=11, color='#102f44')
fig.savefig(root/'results/roles.png', dpi=150)
