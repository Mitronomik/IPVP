"""Descriptive comparison using only preregistered paired intervals."""

from pathlib import Path
import json


def chart():
    a = json.loads(Path("summary.json").read_text())
    b = json.loads(Path("strong/summary.json").read_text())
    ink = "#182d42"
    green = "#00665a"
    amber = "#995015"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="650" viewBox="0 0 1100 650">',
        "<title>IPVP-D v0.8. Эффект онлайн-обучения при двух начальных правилах</title>",
        '<rect width="1100" height="650" fill="#f3f6f7"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, t, size=17, c=ink, bold=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{c}" font-weight="{bold}">{t}</text>'
        )

    def line(x, y, x1, y1, color, weight=1):
        parts.append(
            f'<path d="M{x} {y}L{x1} {y1}" stroke="{color}" stroke-width="{weight}"/>'
        )

    def axis(d):
        return round(566 + 8100 * d, 2)

    label(38, 44, "Помогло ли обучение механизма выбора?", 30, ink, 700)
    label(38, 78, "Разница ранней MSE между замороженным и обучаемым оценщиками", 19)
    label(255, 132, "Обучение увеличило ошибку", 16, amber, 700)
    label(878, 132, "Обучение снизило ошибку", 16, green, 700, "end")
    label(1005, 132, "Разница", 16, ink, 700, "middle")
    for j in range(-3, 4):
        x = axis(j * 0.01)
        line(x, 155, x, 533, "#99aeb6" if j == 0 else "#d2dce0", 2 if j == 0 else 1)
        label(
            x,
            557,
            ("0" if j == 0 else f"{j*.01:+.2f}".replace(".", ",")),
            15,
            ink,
            400,
            "middle",
        )
    for i, group in enumerate([a, b]):
        base = 178 + i * 192
        label(
            38,
            base,
            ["17A  ·  Базовое правило", "17B  ·  Сильное правило"][i],
            17,
            ink,
            700,
        )
        for q, seed in enumerate(list(group)[:3]):
            v = group[seed]["mixed"] if i == 0 else group[seed]
            mean, lo, hi = v["frozen"]["gain"]
            y = base + 39 + q * 50
            color = green if mean > 0 else amber
            label(51, y + 6, f"Серия {q+1}", 17)
            line(axis(lo), y, axis(hi), y, color, 3)
            for x in [axis(lo), axis(hi)]:
                line(x, y - 7, x, y + 7, color, 2)
            parts.append(f'<circle cx="{axis(mean)}" cy="{y}" r="7" fill="{color}"/>')
            label(
                1005, y + 6, f"{mean:+.5f}".replace(".", ","), 18, color, 700, "middle"
            )
    label(
        38,
        599,
        "Точка показывает среднюю разницу за первые 32 прогноза после смены закона. Отрезок – парный 95% интервал.",
        16,
    )
    label(
        38,
        626,
        "В каждой серии 12 жизней. Для 17B использованы новые семена. Порог общего успеха включает выигрыш от 5%.",
        16,
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    Path("effects.svg").write_text(chart())
