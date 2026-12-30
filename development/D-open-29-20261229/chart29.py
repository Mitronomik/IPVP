"""Descriptive coverage and resource curves. Equal-weight lives for the chart."""

import numpy as np
from agent29 import JOBS, N, BUDGET, UNIT
from audit26 import table, write


def series():
    points = []
    records = []
    for seed in JOBS:
        with np.load(f"raw/life{seed}.npz") as archive:
            z = dict(archive)
        cut = int(z["cut"])
        split = np.r_[np.linspace(0, cut, 50, endpoint=False), np.linspace(cut, N, 51)]
        events = z["events"]
        balances = np.vstack([np.full(3, BUDGET), events[0, :, :3, 2]])
        points.append([np.interp(split, np.arange(N + 1), col) for col in balances.T])
        paid, second, _ = np.moveaxis(events[:3, :, 0], -1, 0)
        clean = z["data"][:3, :, 8:]
        error = np.take_along_axis(clean, second[:, :, None], axis=-1)[:, :, 0]
        fit = np.take_along_axis(clean, events[:3, :, 4, 1, None], axis=-1)[:, :, 0]
        for k in (0, 1, 4, 16, 48):
            mask = z["design"][:3, :, 0] == k
            hits = mask & (z["design"][:3, :, 2] == 1)
            bill = paid * z["offers"][None, :, 1] * UNIT
            records.append(
                dict(
                    seed=seed,
                    active=k,
                    n=int(mask.sum()),
                    checks=int(paid[mask].sum()),
                    need_second=int(hits.sum()),
                    free_fix=int(((second == 1) & (paid == 0) & hits).sum()),
                    J=(error + bill)[mask].mean(),
                    fit=fit[mask].mean(),
                )
            )
    table("coverage.csv", records)
    values = np.mean(points, axis=0)
    table(
        "budget.csv",
        [
            dict(index=i, plan=x, myopic=y, pace=z)
            for i, (x, y, z) in enumerate(values.T)
        ],
    )
    return values


def plot(values):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="520" viewBox="0 0 1040 520" role="img" aria-label="Остаток бюджета при поздней смене">',
        '<rect width="100%" height="100%" fill="#f7fafc"/>',
        '<g font-family="Arial,sans-serif">',
    ]

    def label(x, y, s, size=15, color="#233548", weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{s}</text>'
        )

    def line(x, y, end, h, color, w=1):
        out.append(
            f'<line x1="{x}" x2="{end}" y1="{y}" y2="{h}" stroke="{color}" stroke-width="{w}"/>'
        )

    label(
        38, 40, "Остаток бюджета при позднем росте потребности в данных", 25, weight=700
    )
    colors = ["#007260", "#b23f34", "#3f6399"]
    for i, (x, name) in enumerate(
        [
            (48, "Планирование"),
            (295, "Только текущая выгода"),
            (640, "Постепенный доступ по v0.19"),
        ]
    ):
        line(x, 77, x + 25, 77, colors[i], 4)
        label(x + 35, 82, name, 16)
    out.append('<rect x="525" y="130" width="450" height="282" fill="#e2ecef"/>')
    for v in range(0, 121, 30):
        y = 412 - 2.35 * v
        line(75, y, 975, y, "#c6d3db")
        label(62, y + 5, v, 15, anchor="end")
    line(525, 130, 525, 412, "#8193a2", 1.5)
    for i in [2, 1, 0]:
        points = " ".join(f"{75+j*9},{412-v*2.35:.2f}" for j, v in enumerate(values[i]))
        out.append(
            f'<polyline points="{points}" stroke="{colors[i]}" stroke-width="3.5" fill="none"/>'
        )
    for i, offset in enumerate([-13, 20, 7]):
        v = values[i, 50]
        y = 412 - v * 2.35
        out.append(f'<circle cx="525" cy="{y}" r="5" fill="{colors[i]}"/>')
        label(
            546 if i != 2 else 475,
            y + offset,
            f"{v:.1f}".replace(".", ","),
            16,
            colors[i],
            700,
        )
    label(75, 443, "Старт", 16, anchor="middle")
    label(525, 443, "Скрытая смена", 16, weight=700, anchor="middle")
    label(975, 443, "Финиш", 16, anchor="middle")
    label(
        38,
        478,
        "Среднее по 30 жизням на пути L. До и после смены масштабы времени выровнены для графика.",
        15,
    )
    label(
        38,
        500,
        "Остаток включает временно закрытые средства. При постепенном доступе часть лимита так и не открывается.",
        15,
    )
    write("budget.svg", "\n".join(out + ["</g></svg>"]) + "\n")


if __name__ == "__main__":
    plot(series())
