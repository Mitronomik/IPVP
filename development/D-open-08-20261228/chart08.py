"""Descriptive figures using only saved aggregate results."""

import csv
import json
from pathlib import Path
from statistics import mean


def render(root):
    data = json.loads((root / "summary.json").read_text())
    with (root / "exploratory.csv").open() as f:
        extra = list(csv.DictReader(f))

    def avg(field, method="reader", mode="main"):
        return mean(
            v["means"][method][field] for k, v in data.items() if k.endswith(mode)
        )

    def weight(t):
        def val(branch):
            return mean(
                float(r["mean"])
                for r in extra
                if r["condition"] == "main" and r["measure"] == f"weight_{branch}_{t}"
            )

        return val(0) - val(2)

    navy = "#23374b"
    teal = "#006e67"
    orange = "#b14b20"
    muted = "#607384"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="574" viewBox="0 0 1000 574">',
        f'<rect width="1000" height="574" fill="#fafbfc"/><g font-family="Arial, sans-serif" font-size="15" fill="{navy}">',
    ]

    def line(x1, y1, x2, y2, c="#cad3d9", w=1):
        parts.append(
            f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{c}" stroke-width="{w}"/>'
        )

    def label(x, y, s, size=15, c=navy, anchor="start", bold=False):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{700 if bold else 400}" font-size="{size}" fill="{c}">{s}</text>'
        )

    def num(x):
        return f"{100*x:.1f}".replace(".", ",")

    label(35, 38, "Как сеть использовала прежние законы", 24, bold=True)
    label(35, 82, "Вес A при частичном возврате", 18, bold=True)
    label(35, 106, "Превышение над новым законом, п.п.", 15, muted)
    line(60, 300, 450, 300)
    for i, t in enumerate([8, 16, 24, 32]):
        x = 108 + i * 94
        h = weight(t) * 890
        color = teal if t == 32 else muted
        parts.append(
            f'<rect x="{x-24}" y="{300-h}" width="48" height="{h}" fill="{color}"/>'
        )
        label(x, 292 - h, num(weight(t)), 16, color, "middle", True)
        label(x, 322, str(t), 15, navy, "middle")
    parts.append(
        '<path d="M60 211 H450" stroke="#b14b20" stroke-width="2" stroke-dasharray="4,4"/>'
    )
    label(450, 204, "порог 10", 14, orange, "end")
    label(255, 348, "Число наблюдений после смены", 15, muted, "middle")
    label(524, 82, "Точность по 16 ситуациям", 18, bold=True)
    label(524, 106, "13 прежних и 3 изменившихся ответа", 15, muted)
    for y in (50, 75, 100):
        v = 300 - (y - 50) * 3.2
        line(573, v, 951, v)
        label(567, v + 5, str(y) + "%", 14, muted, "end")
    for field, c in [("old", teal), ("changed", orange)]:
        pts = []
        for t in (8, 16, 24, 32, 48, 64, 96, 128):
            v = avg(f"{field}_{t}")
            x = 573 + (t - 8) * 3.15
            y = 300 - (100 * v - 50) * 3.2
            pts.append(f"{x},{y}")
            parts.append(f'<circle cx="{x}" cy="{y}" r="3.5" fill="{c}"/>')
        parts.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{c}" stroke-width="2.6"/>'
        )
    for t in (8, 32, 64, 96, 128):
        label(573 + (t - 8) * 3.15, 322, str(t), 15, navy, "middle")
    label(585, 348, "Прежние", 15, teal)
    label(765, 348, "Изменившиеся", 15, orange)
    line(35, 368, 965, 368)
    label(35, 399, "Прогноз на четырёх скрытых ситуациях", 18, bold=True)
    for i, (name, field, m, mode, col) in enumerate(
        [
            ("Комбинация, шум 6%", "mix", "reader", "main", teal),
            ("Комбинация, шум 12%", "mix", "reader", "stress", teal),
            ("Open 07, шум 6%", "mix", "open07", "main", muted),
            ("Случайное правило, шум 6%", "blind_hidden", "reader", "main", muted),
        ]
    ):
        a = avg(field, m, mode)
        y = 426 + i * 29
        label(35, y + 5, name)
        line(283, y, 283 + 740 * a, y, col, 14)
        label(295 + 740 * a, y + 5, num(a) + "%", 15, col, bold=True)
    label(
        35,
        560,
        "Средние трёх обучений. Вес A на шаге 32 проверялся по протоколу, более ранние точки добавлены после анализа.",
        14,
        muted,
    )
    return "\n".join(parts + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    root = Path("derived")
    (root / "results.svg").write_text(render(root))
