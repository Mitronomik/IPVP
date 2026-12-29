"""Empirical cumulative share initiating a first query to the newly useful channel."""

import csv
from pathlib import Path
import numpy as np
from audit30 import table, write

with Path("recovery.csv").open() as f:
    data = list(csv.DictReader(f))


def series(group):
    lag = np.array([int(r["latency"]) for r in data if r["path"] == group])
    assert len(lag) == 30
    return [int(np.sum((lag > 0) & (lag <= t))) for t in range(193)]


curves = {k: series(k) for k in ("S", "B", "O")}
table(
    "return_curve.csv",
    [dict(t=t, **{k: c[t] for k, c in curves.items()}) for t in range(193)],
)
parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="528" viewBox="0 0 1040 528" role="img" aria-label="Возврат к ставшему полезным источнику">',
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


label(35, 42, "Когда сеть впервые обратилась к новому полезному каналу", 25, weight=700)
colors = {"S": "#007260", "B": "#3047a5", "O": "#b3482e"}
for k, x, n in (
    ("S", 42, "Только канал"),
    ("B", 272, "Канал и происхождение"),
    ("O", 605, "Оба изменения и новый размер архива"),
):
    line(x, 77, x + 25, 77, colors[k], 4)
    label(x + 35, 82, n, 16)


def X(t):
    return 78 + t * 4.75


def Y(n):
    return 424 - n * 9


parts.append('<rect x="78" y="154" width="304" height="270" fill="#e0edea"/>')
for v in range(0, 31, 5):
    line(78, Y(v), 990, Y(v), "#c9d6de")
    label(64, Y(v) + 5, v, 15, anchor="end")
for t in range(0, 193, 32):
    label(X(t), 450, t, 15, anchor="middle")
line(X(64), 154, X(64), 424, "#778c9c", 1.5)
label(78, 133, "Число жизней из 30", 16, weight=600)
label(400, 135, "Порог за 64 шага — минимум 21 жизнь", 16, weight=600)
line(377, Y(21), 387, Y(21), "#233548", 4)
for k, c in curves.items():
    path = (
        "M78 424"
        + "".join(f" H{X(i)} V{Y(c[i])}" for i in range(1, 193) if c[i] != c[i - 1])
        + " H990"
    )
    parts.append(
        f'<path d="{path}" fill="none" stroke="{colors[k]}" stroke-width="3"/>'
    )
    parts.append(
        f'<circle cx="{X(64)}" cy="{Y(c[64])}" r="5" fill="{colors[k]}" stroke="white"/>'
    )
    label(370, Y(c[64]) - 6, c[64], 16, colors[k], 700, anchor="end")
label(
    78,
    486,
    "Шаги с момента скрытого изменения. Затенено зарегистрированное окно первой пробы.",
    15,
)
label(
    78,
    510,
    "Показаны 192 шага, доступные всем жизням. Для зачёта требовалось также повторное использование.",
    15,
)
write("return.svg", "\n".join(parts + ["</g></svg>"]) + "\n")
