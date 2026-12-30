"""Render the existing 24-step windows without smoothing or pooling controllers."""

from pathlib import Path
import json
from xml.etree import ElementTree


def render():
    data = json.loads(Path("stream_summary.json").read_text())
    ink = "#182d42"
    muted = "#506476"
    teal = "#00766c"
    red = "#a53626"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="490" viewBox="0 0 1060 490">',
        "<title>Независимые пары при смене зависимостей между источниками</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, t, size=14, color=ink, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}" fill="{color}">{t}</text>'
        )

    def line(x, y, z, w, c, width=1):
        out.append(
            f'<line x1="{x}" y1="{y}" x2="{z}" y2="{w}" stroke="{c}" stroke-width="{width}"/>'
        )

    label(26, 35, "Как часто сеть находит две независимые проверки", 25, ink, 700)
    for x, c, t in [
        (26, red, "В памяти только выбранные показания"),
        (500, teal, "В памяти все прошлые показания"),
    ]:
        line(x, 67, x + 28, 67, c, 4)
        label(x + 40, 72, t, 16, c, 600)
    for rep, x in [("1", 77), ("2", 593)]:
        label(x, 112, "Контроллер " + rep, 18, ink, 700)
        out.append(
            f'<rect x="{x+108}" y="128" width="162" height="248" fill="#fff0df"/>'
        )
        for offset, t in [(54, "Старт"), (189, "Перестановка"), (351, "Возврат")]:
            label(x + offset, 148, t, 14, muted, 600, "middle")
        for t in (0, 25, 50, 75, 100):
            y = 376 - 2.12 * t
            line(x, y, x + 432, y, "#d4dfe3")
            label(x - 10, y + 5, f"{t}%", 13, muted, 400, "end")
        for j in range(8):
            label(x + 27 + 54 * j, 398, str((j + 1) * 24), 13, muted, 400, "middle")
        for m, c in [("full", teal), ("selective", red)]:
            v = [
                data[rep + "switch"][m][str(j * 24)]["independent"][0] for j in range(8)
            ]
            points = [(x + 27 + 54 * j, 376 - 212 * y) for j, y in enumerate(v)]
            for a, b in zip(points, points[1:]):
                line(*a, *b, c, 3)
            for a, b in points:
                out.append(f'<circle cx="{a}" cy="{b}" r="4.3" fill="{c}"/>')
            for j in [4, 7]:
                a, b = points[j]
                label(
                    a,
                    b - 12,
                    ("%.1f%%" % (100 * v[j])).replace(".", ","),
                    14,
                    c,
                    700,
                    "middle",
                )
    label(
        26,
        440,
        "По горизонтали показан номер последней задачи в каждом окне из 24 задач.",
        16,
    )
    label(
        26,
        467,
        "Обе сети решали одни и те же 64 последовательности. Точность каждого источника оставалась прежней.",
        15,
        muted,
    )
    out.append("</g></svg>")
    svg = "\n".join(out) + "\n"
    ElementTree.fromstring(svg)
    Path("independence.svg").write_text(svg)


if __name__ == "__main__":
    render()
