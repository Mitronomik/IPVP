"""Visualize the first registered mix case, including failed intermediate routes."""

import csv
import json
from pathlib import Path
import numpy as np


def figure():
    with Path("components.csv").open() as f:
        row = next(csv.DictReader(f))
    with np.load("raw/mix1110001.npz") as f:
        states = json.loads(f["0_weights"].tobytes())
    steps = [(t, g) for t, g in states if 455 <= t <= 486]
    assert [t for t, g in steps] == [455, 466, 472, 478, 484]
    assert row["active"] == "12 4 1" and row["sources"] == "226 0 342"
    ink = "#112f45"
    teal = "#00695c"
    amber = "#995011"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="654" viewBox="0 0 1120 654">',
        "<title>Первая сборка IPVP-D v0.7, семя 1115001</title>",
        '<rect width="1120" height="654" fill="#f3f6f7"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, t, size=17, c=ink, bold=400):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{bold}">{t}</text>'
        )

    def rect(x, y, w, h, c="#fff"):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{c}"/>'
        )

    label(38, 42, "Как сеть собрала первую новую комбинацию", 29, ink, 700)
    label(
        38,
        76,
        "IPVP-D v0.7    /    Поток 1115001    /    Смена закона на шаге 455 скрыта от агента",
        17,
    )
    for i, (k, t) in enumerate([(12, 226), (1, 342), (4, 0)]):
        x = 38 + 351 * i
        color = teal if t else amber
        rect(x, 105, 338, 95)
        label(x + 16, 141, f"Модуль {k}", 21, color, 700)
        label(
            x + 16,
            174,
            f"Копия из записи на шаге {t}" if t else "Новые веса после смены знака",
            16,
        )
    rect(38, 219, 565, 393)
    label(59, 256, "Как менялся активный граф", 21, ink, 700)
    label(59, 291, "Шаг", 16)
    label(164, 291, "Ключи модулей после ответа", 16)
    for i, (t, g) in enumerate(steps):
        y = 321 + i * 52
        label(60, y + 9, str(t), 19, ink, 700)
        if not g[0]:
            label(164, y + 9, "Тревога, осталась базовая сеть", 17)
        for j, (k, s) in enumerate(zip(g[0], g[2])):
            c, bg = (
                (teal, "#d8f3eb")
                if s
                else ((amber, "#ffebd4") if k == 4 else (ink, "#e8eef2"))
            )
            rect(164 + 80 * j, y - 18, 66, 38, bg)
            label(183 + 80 * j, y + 8, str(k), 20, c, 700)
    label(59, 588, "На 30-м ответе остались три нужных модуля.", 17)
    rect(620, 219, 458, 393)
    label(642, 256, "Что даёт каждый старый модуль", 21, ink, 700)
    label(642, 291, "MSE на 256 новых командах, меньше лучше", 16)
    m = float(row["mse32"])
    for i, (txt, val) in enumerate(
        [
            ("Весь граф", m),
            ("Без модуля 12", m + float(row["delta_a"])),
            ("Без модуля 1", m + float(row["delta_b"])),
        ]
    ):
        y = 330 + 85 * i
        label(642, y, txt, 17)
        label(964, y, f"{val:.5f}".replace(".", ","), 18, ink, 700)
        rect(642, y + 12, 400, 16, "#edf1f3")
        rect(642, y + 12, round(400 * val / 0.26, 2), 16, teal if i == 0 else "#527591")
    label(642, 588, "Срез после 32 ответов, без дообучения.", 17)
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    Path("assembly.svg").write_text(figure())
