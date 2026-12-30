"""Reproducible figure. All ratios in the same registered groups."""

from pathlib import Path
import json
from agent32 import JOBS
from audit26 import write

s = json.loads(Path("summary.json").read_text())
d = s["pooled"]
assert len(JOBS) == 30
parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="552" viewBox="0 0 1000 552" role="img" aria-labelledby="title">',
    '<title id="title">Выбор, проверка и возврат исправления</title>',
    '<rect width="1000" height="552" fill="#f8fafc"/>',
]


def label(x, y, t, size=16, color="#142e43", weight=400, anchor="start"):
    parts.append(
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-family="Arial,sans-serif" font-weight="{weight}" font-size="{size}">{t}</text>'
    )


def line(x, y, x2, y2, c, w=1):
    parts.append(
        f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
    )


label(28, 38, "После отказа вернуться труднее", 26, weight=700)
label(28, 68, "30 независимых запусков  ·  доли по каждому критерию, в процентах", 17)
for j, (x, k, name) in enumerate(
    [
        (30, 0, "v0.23"),
        (213, 5, "Без отдельной пробы"),
        (507, 9, "Правило восьми наблюдений"),
    ]
):
    color = ["#087668", "#bb6726", "#3759bf"][j]
    line(x, 102, x + 24, 102, color, 7)
    label(x + 35, 107, name)
for tick in (0, 25, 50, 75, 100):
    x = 357 + 5.25 * tick
    line(x, 142, x, 507, "#dae3eb")
    label(x, 134, str(tick), 14, anchor="middle")
for i, (key, name) in enumerate(
    [
        ("U_accept", "Сохранение полезных покупок"),
        ("D_reject", "Отмена после поломки"),
        ("D_cycle", "Проверка и отмена за 48 шагов"),
        ("R_accept", "Покупки после восстановления"),
        ("R_cycle", "Полный цикл с новой пробой"),
    ]
):
    y = 180 + 72 * i
    label(26, y + 4, name, 16, weight=600)
    for k, color, dy in [(0, "#087668", -19), (5, "#bb6726", 0), (9, "#3759bf", 19)]:
        val = d[key][k] * 100
        x = 357 + 5.25 * val
        line(357, y + dy, x, y + dy, color, 7)
        label(x + 10, y + dy + 5, f"{val:.1f}%".replace(".", ","), 14, color, 600)
label(
    28,
    532,
    "Строки 3 и 5 требуют оплаченной диагностики. Вариант без неё по определению получает ноль.",
    15,
)
write("review.svg", "\n".join(parts + ["</svg>"]) + "\n")
