"""Generate an exact trajectory from the first unseen 15B life."""

from pathlib import Path
import numpy as np


def chart():
    with np.load("recent/open1010001.npz") as f:
        cuts = f["0_cuts"]
        orders = f["0_orders"]
        width = 4 + 2 * f["0_width"][0]
        events = f["0_events"]
        err = f["0_err"]
    n = len(width)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="585" viewBox="0 0 1150 585">',
        '<rect width="100%" height="100%" fill="#fafbfc"/>',
        '<g font-family="Arial,sans-serif" fill="#16293a">',
    ]

    def label(x, y, t, size=15, color="#16293a", align="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{color}">{t}</text>'
        )

    def pos(t):
        return round(75 + 1030 * t / n, 2)

    def line(x, y, x2, y2, c):
        parts.append(f'<path d="M{x} {y}L{x2} {y2}" stroke="{c}" fill="none"/>')

    label(35, 38, "IPVP-D v0.6   ·   Как менялась сеть в течение одной жизни", 25)
    label(
        35,
        68,
        "Первый поток 15B, семя 1016001. Числа над участками показывают скрытый от агента порядок закона.",
        16,
    )
    for i, (left, r, d) in enumerate(zip(cuts, cuts[1:], orders)):
        shade = "#e5edf5" if i % 2 == 0 else "#f2f5f8"
        parts.append(
            f'<rect x="{pos(left)}" y="106" width="{pos(r)-pos(left):.2f}" height="375" fill="{shade}"/>'
        )
        label(pos((left + r) / 2), 98, d, 16, align="middle")
    for v in [4, 8, 12, 16, 20, 24]:
        y = 276 - 7 * (v - 4)
        label(62, y + 5, v, 13, align="end")
        line(75, y, 1105, y, "#c9d4df")

    def plot(x, y, c):
        pts = " ".join(f"{pos(t)},{v:.2f}" for t, v in zip(x, y))
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2.5" stroke-linejoin="round"/>'
        )

    t = np.arange(n)
    plot(
        np.stack([t, t + 1], 1).ravel(), np.repeat(276 - 7 * (width - 4), 2), "#086565"
    )
    for g, i, alarm, _, _, key in events:
        if g != 0:
            continue
        if key >= 0:
            parts.append(
                f'<circle cx="{pos(i)}" cy="{276-7*(width[i]-4)}" r="5" fill="#ce5a19"/>'
            )
    label(80, 307, "Активные скрытые узлы", 16, "#086565")
    label(350, 307, "●  Активация из архива", 16, "#ce5a19")
    for v in [0, 0.5, 1.0, 1.5]:
        y = 481 - v * 100
        label(63, y + 4, v, 13, align="end")
        line(75, y, 1105, y, "#c9d4df")
    for k, color in [(1, "#905596"), (0, "#086565")]:
        values = np.convolve(err[k], np.ones(16) / 16, "valid")
        assert values.max() < 1.7
        plot(np.arange(16, n + 1), 481 - values * 100, color)
    for t in (0, 400, 800, 1200, 1600, n):
        label(pos(t), 504, t, 13, align="middle")
    label(75, 535, "Средняя ошибка за 16 наблюдений", 16)
    label(397, 535, "С архивом", 16, "#086565")
    label(526, 535, "Без архива", 16, "#905596")
    label(1105, 535, "Наблюдения", 15, align="end")
    label(
        75,
        564,
        "Вертикальные полосы отмечают границы законов только для читателя. График отражает один запуск.",
        14,
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    Path("life.svg").write_text(chart())
