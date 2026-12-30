"""Average remaining budget at aligned boundaries. Alignment is for display only."""

import json
from pathlib import Path
import numpy as np
from agent28 import JOBS, BUDGET
from audit26 import write, table


def aligned(spending, c):
    left = BUDGET - np.r_[0, spending.cumsum()]
    index = np.r_[
        np.concatenate(
            [np.linspace(a, b, 24, endpoint=False) for a, b in zip(c, c[1:])]
        ),
        c[-1],
    ]
    return np.interp(index, np.arange(len(left)), left)


paths = []
pace = json.loads(Path("pace.json").read_text())
for seed in JOBS:
    with np.load(f"raw/life{seed}.npz") as z:
        price = z["offers"][:, 1]
        paid = z["events"][:, :, 0, 0]
        limited = np.unpackbits(np.array(pace[str(seed)][0], np.uint8))[: len(price)]
        paths.append(
            [
                aligned(mask.astype(int) * price, z["cuts"])
                for mask in (paid[0], limited, paid[5])
            ]
        )
data = np.mean(paths, axis=0)
table(
    "budget.csv",
    [
        dict(phase=i, change=a, limited=b, stable=c)
        for i, (a, b, c) in enumerate(data[:, ::24].T)
    ],
)
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="510" viewBox="0 0 1040 510" role="img" aria-label="Остаток бюджета по фазам симуляции">',
    '<rect width="100%" height="100%" fill="#f7fafc"/>',
    '<g font-family="Arial,sans-serif">',
]


def label(x, y, s, size=15, color="#233548", weight=400, anchor="start"):
    svg.append(
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{s}</text>'
    )


def line(x, y, end, h, color, w=1):
    svg.append(
        f'<line x1="{x}" x2="{end}" y1="{y}" y2="{h}" stroke="{color}" stroke-width="{w}"/>'
    )


label(38, 40, "Сколько осталось из 120 единиц бюджета", 26, weight=700)
colors = ["#b23f34", "#3169aa", "#007561"]
for i, (x, name) in enumerate(
    [
        (42, "v0.19 при сменах"),
        (297, "С ограничением темпа расходов"),
        (690, "v0.19 в стабильной среде"),
    ]
):
    line(x, 77, x + 25, 77, colors[i], 4)
    label(x + 35, 82, name, 16)
svg.append('<rect x="678" y="118" width="150" height="288" fill="#ffe8c7"/>')
for v in range(0, 121, 30):
    y = 406 - 2.4 * v
    line(78, y, 978, y, "#c6d3db")
    label(64, y + 5, v, 15, anchor="end")
for j, name in enumerate(
    ["A", "Смена P", "Возврат A", "Неполная B", "Новая C", "Возврат B"]
):
    x = 78 + j * 150
    line(x, 118, x, 406, "#d4dfe8")
    label(x + 75, 435, name, 16, weight=600, anchor="middle")
for i in [2, 1, 0]:
    points = " ".join(f"{78+j*6.25:.2f},{406-v*2.4:.2f}" for j, v in enumerate(data[i]))
    svg.append(
        f'<polyline points="{points}" stroke="{colors[i]}" stroke-width="3.5" fill="none"/>'
    )
label(694, 163, "29 из 30", 20, colors[0], 700)
label(694, 187, "без средств", 15, colors[0])
label(694, 207, "к началу C", 15, colors[0])
label(
    38,
    480,
    "Средние по 30 жизням. Длительности фаз выровнены для графика. В стабильной среде везде действует A.",
    15,
)
write("budget.svg", "\n".join(svg + ["</g></svg>"]) + "\n")
