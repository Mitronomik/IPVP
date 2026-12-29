"""Descriptive contrasts between strategies. Render deterministic portable SVG."""

from pathlib import Path
import json
from xml.etree import ElementTree as ET


def chart():
    a, b, c = (
        json.loads(Path(p + "summary.json").read_text())["pooled"]
        for p in ("", "transfer/", "order/")
    )
    a = a["mixed"]
    svg = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 900 542", role="img"
    )
    ET.SubElement(
        svg, "title"
    ).text = "Выигрыш в ранней MSE по сравнению с контролями и 95% интервалы"

    def label(x, y, s, size=17, weight="400", color="#14304b"):
        ET.SubElement(
            svg,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            style=f"font:{weight} {size}px Arial,sans-serif",
        ).text = s

    def line(x, y, x1, y1, color, w):
        ET.SubElement(
            svg,
            "line",
            x1=str(x),
            y1=str(y),
            x2=str(x1),
            y2=str(y1),
            stroke=color,
            **{"stroke-width": str(w)},
        )

    ET.SubElement(svg, "rect", width="900", height="542", fill="#f7fafb", rx="14")
    label(26, 39, "Как менялась ошибка прогноза", 26, "700")
    label(26, 70, "MSE контроля минус MSE агента. Правее нуля — выигрыш агента.", 18)

    def pos(x):
        return round(408 + 2500 * x, 2)

    for i in range(5):
        x = pos(i * 0.04)
        line(x, 101, x, 467, "#8294a0" if i == 0 else "#d7e2e9", 1.5)
        label(x - 15, 94, ("%.2f" % (i * 0.04)).replace(".", ","), 14)

    def row(y, name, v):
        d, lo, h = v["gain"]
        color = "#02756e" if lo > 0 else "#b45309"
        label(27, y + 6, name)
        line(pos(lo), y, pos(h), y, color, 3)
        for x in (pos(lo), pos(h)):
            line(x, y - 6, x, y + 6, color, 2)
        ET.SubElement(svg, "circle", cx=str(pos(d)), cy=str(y), r="6", fill=color)
        label(819, y + 6, ("%.3f" % d).replace(".", ","), 17, "700", color)

    label(26, 122, "19A   Поиск в потоке", 19, "700")
    for j, (k, s) in enumerate(
        [
            ("fresh", "Поиск без библиотеки"),
            ("random", "Случайные замены"),
            ("recent", "Выбор по давности успеха"),
        ]
    ):
        row(153 + 34 * j, s, a[k])
    label(26, 264, "19B   Перенос программ", 19, "700")
    row(295, "Случайные, те же законы", b["linked"]["matched"])
    row(329, "Чужие, те же законы", b["linked"]["donor"])
    row(363, "Случайные, другие законы", b["unrelated"]["matched"])
    label(26, 408, "19C   Порядок операций", 19, "700")
    row(441, "Обратный порядок", c)
    line(26, 477, 874, 477, "#c9dbe3", 1)
    label(
        26,
        502,
        "Показаны средние и 95% интервалы по 30 парам. Критерии проверялись отдельно в каждой серии.",
        15,
    )
    label(
        26,
        525,
        "В 19A учитывались последние 8 участков, в 19B и 19C — все 20. Окно прогноза — 32 шага.",
        15,
    )
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    Path("effects.svg").write_text(chart())
