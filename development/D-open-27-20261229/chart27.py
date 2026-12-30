"""One panel per registered series. Each dot is a paired life."""

import csv
from pathlib import Path
from agent27 import JOBS
from audit26 import write

with Path("arms.csv").open() as f:
    data = {
        (int(r["seed"]), r["policy"]): float(r["primary"]) for r in csv.DictReader(f)
    }

parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="552" viewBox="0 0 1040 552" role="img" aria-label="Первичная ошибка в каждой из 30 жизней">',
    '<rect width="100%" height="100%" fill="#f7fafc"/>',
    '<g font-family="Arial,sans-serif">',
]


def label(x, y, s, size=15, color="#233548", weight=400, anchor="start"):
    parts.append(
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{s}</text>'
    )


def line(x, y, end, h, color, w=1):
    parts.append(
        f'<line x1="{x}" x2="{end}" y1="{y}" y2="{h}" stroke="{color}" stroke-width="{w}"/>'
    )


def dot(x, y, c):
    parts.append(
        f'<circle cx="{x}" cy="{y}" r="5" fill="{c}" stroke="white" stroke-width="1"/>'
    )


def height(v):
    return round(475 - 350 * v / upper, 2)


upper = max(0.12, round(max(data.values()) + 0.03, 1) + 0.05)
label(40, 40, "Где v0.18 снизила ошибку", 26, weight=700)
for x, n, color in [(45, "v0.17", "#b44136"), (160, "v0.18", "#00766c")]:
    dot(x, 77, color)
    label(x + 12, 82, n, 17, color, 700)
label(280, 82, "Линия соединяет результаты на одном семени. Ниже — лучше.", 16)
for j in range(3):
    left = 86 + 312 * j
    label(left + 135, 121, f"Серия {j+1}", 16, weight=700, anchor="middle")
    for step in range(int(upper * 20) + 1):
        v = step / 20
        y = height(v)
        line(left, y, left + 270, y, "#d6dfe7")
        if not j:
            label(73, y + 5, f"{v:.2f}".replace(".", ","), 14, anchor="end")
    line(left, height(0.08), left + 270, height(0.08), "#ad7625", 2)
for i, seed in enumerate(JOBS):
    x = 100 + 312 * (i // 10) + 27 * (i % 10)
    y1 = height(data[seed, "v17"])
    y2 = height(data[seed, "progress"])
    line(x - 3, y1, x + 3, y2, "#7f92a6", 2)
    dot(x - 3, y1, "#b44136")
    dot(x + 3, y2, "#00766c")
    label(x, 496, str(i % 10 + 1), 13, anchor="middle")
line(85, 524, 109, 524, "#ad7625", 2)
label(120, 529, "Порог крупного провала 0,08", 15)
label(
    980, 529, "По вертикали MSE, по горизонтали номер жизни в серии", 15, anchor="end"
)
write("risk.svg", "\n".join(parts + ["</g></svg>"]) + "\n")
