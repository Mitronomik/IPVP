"""Paired loss changes for the three post-hoc allocation interventions."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET


def chart():
    s = json.loads(Path("exploratory.json").read_text())
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="344" viewBox="0 0 1000 344" role="img" aria-labelledby="title desc">',
        '<title id="title">Когда помогает временная остановка роста</title>',
        '<desc id="desc">Разность средних квадратичных ошибок между копией без роста и обычным агентом. При ремонте и возврате запрет роста снижает ошибку, на новой раскладке повышает.</desc>',
        '<rect width="1000" height="344" rx="14" fill="#f6f8fc"/>',
        '<g font-family="Arial, sans-serif" fill="#152942">',
    ]

    def label(x, y, size, msg, anchor="start", bold=400):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{bold}">{msg}</text>'
        )

    def line(x, y, end, v, color="#cfd8e5", width=1):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{end}" y2="{v}" stroke="{color}" stroke-width="{width}"/>'
        )

    label(27, 38, 25, "Как меняется ошибка прогноза при запрете роста", bold=700)
    label(
        27,
        67,
        16,
        "Дополнительный опыт   ·   30 парных жизней   ·   Разность MSE с 95% интервалами",
    )

    def pos(x):
        return 656 + 16000 * x

    def fmt(x):
        return f"{x:+.4f}".replace(".", ",").replace("-", "−")

    for x in (-0.025, -0.02, -0.015, -0.01, -0.005, 0, 0.005, 0.01):
        line(
            pos(x),
            100,
            pos(x),
            260,
            "#64748b" if x == 0 else "#d7dfe9",
            2 if x == 0 else 1,
        )
        label(pos(x), 281, 13, fmt(x) if x else "0", "middle")
    for i, (k, name) in enumerate(
        (
            ("return_mse", "Возврат к знакомому"),
            ("fault_mse", "Ремонт одной связи"),
            ("C_mse", "Новая раскладка"),
        )
    ):
        y = 128 + 52 * i
        v, lo, hi = s[k]["change"]
        color = "#087361" if v < 0 else "#b54518"
        label(27, y + 6, 17, name)
        line(pos(lo), y, pos(hi), y, color, 4)
        for t in (lo, hi):
            line(pos(t), y - 7, pos(t), y + 7, color, 2)
        svg.append(
            f'<circle cx="{pos(v)}" cy="{y}" r="8" fill="{color}" stroke="white" stroke-width="2"/>'
        )
        label(963, y + 6, 18, fmt(v), "end", 700)
    label(256, 320, 16, "Меньше ошибка без роста", bold=700)
    label(963, 320, 16, "Меньше ошибка с ростом", "end", 700)
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    data = chart()
    ET.fromstring(data)
    Path("effects.svg").write_text(data)
