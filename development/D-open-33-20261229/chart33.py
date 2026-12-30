"""Generate the figure from unrounded preregistered results."""

from pathlib import Path
import json
from agent33 import METHODS
from audit26 import write

s = json.loads(Path("summary.json").read_text())
d = s["pooled"]
assert tuple(s["methods"]) == METHODS
parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="507" viewBox="0 0 1000 507" role="img" aria-labelledby="title">',
    '<title id="title">Частота проверок и выбор независимого адреса</title>',
    '<rect width="1000" height="507" fill="#f8fafc"/>',
]


def label(x, y, t, size=16, color="#142e43", weight=400, anchor="start"):
    parts.append(
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-family="Arial,sans-serif" font-weight="{weight}">{t}</text>'
    )


def line(x, y, x2, y2, c, w=1):
    parts.append(
        f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
    )


label(28, 38, "Сеть различает риск, но теряет независимый источник", 25, weight=700)
label(28, 68, "Доли за последние 96 шагов по 30 жизням", 17)
for j, (x, k, name) in enumerate(
    [(30, 0, "v0.24"), (213, 4, "Случайный адрес"), (507, 6, "Правило разногласий")]
):
    color = ["#087668", "#bb6726", "#3759bf"][j]
    line(x, 102, x + 24, 102, color, 7)
    label(x + 35, 107, name)
for tick in (0, 25, 50, 75, 100):
    x = 357 + 5.25 * tick
    line(x, 142, x, 445, "#dae3eb")
    label(x, 134, str(tick), 14, anchor="middle")
for i, (key, name) in enumerate(
    [
        ("F_risk", "Проверки в проблемной группе"),
        ("F_safe", "Проверки в исправной группе"),
        ("F_share", "Верный адрес без перестановки"),
        ("S_share", "Верный адрес после перестановки"),
    ]
):
    y = 180 + 78 * i
    label(26, y + 4, name, 16, weight=600)
    for k, color, dy in [(0, "#087668", -19), (4, "#bb6726", 0), (6, "#3759bf", 19)]:
        val = d[key][k] * 100
        x = 357 + 5.25 * val
        line(357, y + dy, x, y + dy, color, 7)
        label(x + 10, y + dy + 5, f"{val:.1f}%".replace(".", ","), 14, color, 600)
label(
    28,
    478,
    "Первые две строки — доля задач с дополнительной проверкой. Нижние — доля независимых проверок.",
    15,
)
write("choice.svg", "\n".join(parts + ["</svg>"]) + "\n")
