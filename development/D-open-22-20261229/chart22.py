"""Generate recovery curves and the direct frozen comparison from archived summaries."""

from pathlib import Path
import json
from xml.etree import ElementTree as ET


def chart():
    curves = json.loads(Path("diagnostics.json").read_text())["by_eight"]
    results = json.loads(Path("summary.json").read_text())["pooled"]
    svg = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 960 672", role="img"
    )
    ET.SubElement(
        svg, "title"
    ).text = "Динамика точности при возврате A и B в 30 жизнях"

    def rect(x, y, w, h, fill):
        ET.SubElement(
            svg, "rect", x=str(x), y=str(y), width=str(w), height=str(h), fill=fill
        )

    def label(x, y, s, size=16, bold=False, fill="#18314b"):
        ET.SubElement(
            svg,
            "text",
            x=str(x),
            y=str(y),
            fill=fill,
            style=f"font:{700 if bold else 400} {size}px Arial,sans-serif",
        ).text = s

    def line(points, color, thick, dash="none"):
        ET.SubElement(
            svg,
            "polyline",
            points=" ".join(f"{x:.2f},{y:.2f}" for x, y in points),
            fill="none",
            stroke=color,
            **{"stroke-width": str(thick), "stroke-dasharray": dash},
        )

    rect(0, 0, 960, 672, "#f7fafb")
    label(26, 39, "Как быстро восстанавливается точность первого чтения", 25, True)
    legend = [
        (0, "Нейронный выбор", "#007567", "none"),
        (3, "Простой архив", "#94502b", "6 4"),
        (1, "Дообучение", "#546f9b", "none"),
    ]
    for p, (_, name, color, dash) in enumerate(legend):
        left = 27 + p * 291
        line([(left, 77), (left + 32, 77)], color, 4, dash)
        label(left + 44, 82, name)
    for j, title in enumerate(
        ["Возврат исходной карты A", "Возврат выученной карты B"]
    ):
        x0 = 78 + 465 * j
        label(x0 - 46, 130, title, 19, True)
        rect(x0, 156, 111, 200, "#e0efed")
        for tick in range(5):
            y = 356 - 50 * tick
            line([(x0, y), (x0 + 370, y)], "#cbd8e1", 1)
            label(x0 - 47, y + 5, f"{tick*25}%", 14)
        for t in (0, 24, 48, 80):
            label(x0 + 370 * t / 80 - 6, 380, str(t), 14)
        for i, _, color, dash in reversed(legend):
            pts = [
                (x0 + (k + 0.5) * 37, 356 - 200 * v[i]) for k, v in enumerate(curves[j])
            ]
            line(pts, color, 3, dash)
            for x, y in pts:
                ET.SubElement(svg, "circle", cx=str(x), cy=str(y), r="3", fill=color)
    label(
        27,
        416,
        "Каждая точка — 8 запросов. Заливка отмечает первые 24 запроса после скрытой смены.",
        16,
    )
    label(27, 461, "Когда веса заморожены", 20, True)
    label(27, 489, "Точность на первых 24 запросах", 16)
    label(435, 489, "Карта A", 16, True)
    label(690, 489, "Карта B", 16, True)
    for k, name in enumerate(
        [
            "Доступен весь архив",
            "Оставлена последняя активная карта",
            "Удалены только снимки первого B",
        ]
    ):
        y = 529 + k * 38
        label(27, y, name)
        for i, x in enumerate((435, 690)):
            if not i and k == 2:
                label(x, y, "—")
                continue
            v = results[f"ABAB_{i+2}_frozen"][k][0]
            rect(x, y - 13, 142, 13, "#dbe6ea")
            rect(x, y - 13, 142 * v, 13, "#007567" if k == 0 else "#557299")
            label(x + 151, y, ("%.1f%%" % (v * 100)).replace(".", ","), 16, True)
    label(
        27,
        647,
        "Средние по 30 жизням. В нижнем сравнении меняется только доступность карт и история чтений.",
        15,
    )
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    Path("effects.svg").write_text(chart())
