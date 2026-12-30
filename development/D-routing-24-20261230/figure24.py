"""Show the initial-address share on the first three scheduled purchases of each period."""
from pathlib import Path
import sys
import numpy as np


INK, GRID, BLUE, ORANGE, GRAY = "#162e44", "#dce6ee", "#006b85", "#a74416", "#5f7181"


def text(x, y, value, size=16, color=INK, anchor="middle", weight=400):
    print(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
          f'font-weight="{weight}" fill="{color}">{value}</text>')


def line(x1, y1, x2, y2, color, width=1, dash=""):
    print(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
          f'stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>')


def panel(a, x, title):
    text(x+245, 114, title, size=20, weight=700)
    points = [x+110, x+174, x+238, x+320, x+384, x+448]
    for i, stage in enumerate(("После смены", "После возврата")):
        text(points[i*3+1], 148, stage, weight=600)
        for k in range(3):
            text(points[i*3+k], 392, k+1, color=GRAY)
    for v in range(0, 101, 25):
        y = 365 - 2*v
        line(x+80, y, x+478, y, GRID if v != 50 else "#8497aa", dash="5 5" if v == 50 else "")
        text(x+68, y+5, f"{v}%", size=14, color=GRAY, anchor="end")
    line(x+279, 127, x+279, 481, GRID)
    for w, j, color, label, y in ((0, 0, GRAY, "Стаб.", 476),
                                 (2, 4, ORANGE, "EMA", 450),
                                 (2, 0, BLUE, "Full", 424)):
        q = a[:, w:w+2, :, :, j]
        assert (q >= 2).all()
        share = (q == np.array([2, 3])[None, :, None, None]).mean(axis=(0, 1)).reshape(6)
        loc = 365 - 200*share
        text(x+65, y, label, size=15, color=color, anchor="end", weight=700)
        for k, xx in enumerate(points):
            if k % 3 != 0:
                line(points[k-1], loc[k-1], xx, loc[k], color, 3, "5 4" if w == 0 else "")
            if w == 0:
                print(f'<circle cx="{xx}" cy="{loc[k]}" r="6" stroke="{color}" stroke-width="2" fill="white"/>')
            elif j == 4:
                print(f'<rect x="{xx-5}" y="{loc[k]-5}" width="10" height="10" fill="{color}"/>')
            else:
                print(f'<circle cx="{xx}" cy="{loc[k]}" r="4.5" fill="{color}"/>')
            text(xx, y, f"{share[k]*100:.1f}".replace(".", ","), color=color,
                 size=16, weight=700 if w == 2 and j == 0 else 400)


def plot(path):
    print('<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="560" viewBox="0 0 1060 560" '
          'role="img" aria-labelledby="title description" font-family="Arial, sans-serif">')
    print('<title id="title">Выбор первоначально точного датчика</title>')
    print('<desc id="description">Доли по трём покупкам после смены и возврата для двух панелей.</desc>')
    print('<rect width="1060" height="560" fill="white"/>')
    text(32, 38, "Как часто контроллер выбирает первоначально точный датчик", 25, anchor="start", weight=700)
    text(32, 69, "После смены точнее другой датчик, после возврата — исходный. Номера обозначают покупки.", 17, anchor="start")
    with np.load(path / "paired.npz", allow_pickle=False) as archive:
        panel(archive["test_early"], 20, "Test  ·  точность 90%")
        panel(archive["confirm_early"], 540, "Confirm  ·  точность 80%")
    line(530, 93, 530, 484, GRID)
    text(32, 515, "Значения в процентах по 128 линиям, двум начальным ролям дан одинаковый вес.", 16, anchor="start")
    text(32, 540, "Стаб. — тот же Full на тех же шагах без смены. Первая покупка после смены предшествует новому ответу.",
         16, anchor="start")
    print("</svg>")


if __name__ == "__main__":
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit("python3 -B figure24.py RESULTS")
    plot(Path(sys.argv[1]))
