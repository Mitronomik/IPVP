"""Render nested counts for the registered switch path."""

import json
from pathlib import Path
import agent34  # noqa: F401
from audit26 import write

s = json.loads(Path("summary.json").read_text())
d = s["pooled"]
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="950" height="415" viewBox="0 0 950 415" role="img">',
    "<title>Обращения к ранее игнорируемому источнику после смены его роли</title>",
    '<rect width="950" height="415" fill="#f8fafc"/>',
    '<g font-family="Arial, sans-serif" fill="#152d45">',
]


def label(x, y, text, size=17, weight=400):
    svg.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{text}</text>'
    )


label(30, 42, "Как часто сеть возвращалась к пропущенному источнику", 26, 700)
label(
    30,
    73,
    "Сценарий S  ·  30 запусков на метод  ·  Каждый следующий столбец учитывает условия предыдущего",
)
for i, (name, key) in enumerate(
    zip(
        ("Перекос до смены", "Первая проба", "Ещё две пробы"),
        ("S_focus", "S_first", "S_cycle"),
        strict=True,
    )
):
    x = 225 + i * 240
    label(x, 123, name, 18, 600)
    for k, (m, title, color) in enumerate(
        (
            ("v24", "v0.24", "#67798d"),
            ("search", "v0.25", "#06776a"),
            ("window", "Правило окна", "#985126"),
        )
    ):
        j = s["methods"].index(m)
        y = 151 + 58 * k
        n = round(d[key][j] * 30)
        if i == 0:
            label(30, y + 20, title, 19, 600)
        svg.extend(
            [
                f'<rect x="{x}" y="{y}" width="{w}" height="26" fill="{c}" rx="3"/>'
                for w, c in ((165, "#e3eaf0"), (5.5 * n, color))
            ]
        )
        label(x + 175, y + 20, n, 20, 700)
label(
    30,
    345,
    "Перекос — как минимум 6 покупок у прежнего источника и максимум одна у другого среди последних 8.",
    16,
)
label(
    30,
    372,
    "Первая дополнительная проба у другого источника нужна за 48 шагов после смены, все три — за 80.",
    16,
)
svg.append("</g></svg>")
write("switch.svg", "\n".join(svg) + "\n")
