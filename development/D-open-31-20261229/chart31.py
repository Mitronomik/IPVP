"""Generate vector figure from the frozen summary."""

import json
from pathlib import Path
import agent31
from audit26 import write

d = json.loads(Path("summary.json").read_text())["pooled"]
assert agent31.METHODS[:3] == ("repair", "off", "replace")
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="555" viewBox="0 0 1000 555" role="img" aria-labelledby="title">',
    '<title id="title">Потери при разных способах принятия решений</title>',
    '<rect width="1000" height="555" fill="#fafbfd"/>',
]


def label(x, y, t, size=16, color="#193047", bold=400, anchor="start"):
    svg.append(
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-family="Arial,sans-serif" font-weight="{bold}" font-size="{size}">{t}</text>'
    )


def line(x, y, x2, y2, c, w=1):
    svg.append(
        f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
    )


def mark(x, y, k):
    if k == 2:
        svg.append(f'<path d="M{x} {y-6} l6 6 -6 6 -6 -6Z" fill="#155fc7"/>')
    else:
        color = "#087668" if k == 0 else "#bd522d"
        svg.append(f'<circle cx="{x}" cy="{y}" r="5.6" fill="{color}"/>')


label(28, 38, "Цена исправления решения", 26, bold=700)
label(28, 66, "Средние потери J за 320 шагов в 30 жизнях. Левее — лучше.", 17)
for x, k, txt in (
    (36, 1, "Без исправления"),
    (250, 0, "Обучаемое переключение"),
    (554, 2, "Постоянная замена"),
):
    mark(x, 99, k)
    label(x + 15, 105, txt)


def pos(j):
    return round(315 + (j - 0.024) * 27200, 2)


for i in range(24, 46, 4):
    x = pos(i / 1000)
    line(x, 144, x, 516, "#dbe1ea")
    label(x, 135, ("0,%03d" % i), 14, anchor="middle")
label(968, 135, "Эффект", 14, anchor="end")
for j, (key, name) in enumerate(
    zip(
        agent31.PATHS,
        [
            "Стабильный мир",
            "Запрет проверок",
            "Игнорирование резерва",
            "Временный запрет",
            "Инверсия риска",
            "Смена закона",
            "Бесполезный канал",
        ],
        strict=True,
    )
):
    y = 170 + j * 53
    label(28, y + 5, key, 16, bold=700)
    label(60, y + 5, name)
    a, b, c = d[key][:3]
    x1, x2 = pos(a), pos(b)
    line(x1, y, x2, y, "#aab8ca", 3)
    for k, x in enumerate((x1, x2, pos(c))):
        mark(x, y + [0, -10, 10][k], k)
    v = 100 * (b - a) / b
    label(
        968,
        y + 5,
        f"{v:+.2f}%".replace(".", ","),
        16,
        "#087668" if v >= 0 else "#ac4324",
        700,
        "end",
    )
label(
    28,
    541,
    "Эффект — снижение J при обучаемом переключении относительно отсутствия исправлений.",
    15,
)
write("choices.svg", "\n".join(svg + ["</svg>"]) + "\n")
