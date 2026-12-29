"""Descriptive results of two distinct tests. All numbers from saved archives."""

from pathlib import Path
import json
from xml.etree import ElementTree as ET


def chart():
    a = json.loads(Path("summary.json").read_text())["pooled"]["fault"]
    b = json.loads(Path("address/summary.json").read_text())["pooled"]
    svg = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 920 610", role="img"
    )
    ET.SubElement(
        svg, "title"
    ).text = "Результаты выбора способа поиска и восстановления адресации"

    def rect(x, y, w, h, fill):
        ET.SubElement(
            svg,
            "rect",
            x=str(x),
            y=str(y),
            width=str(w),
            height=str(h),
            fill=fill,
            rx="4",
        )

    def label(x, y, s, size=17, bold=False, fill="#18314b"):
        ET.SubElement(
            svg,
            "text",
            x=str(x),
            y=str(y),
            fill=fill,
            style=f"font:{700 if bold else 400} {size}px Arial,sans-serif",
        ).text = s

    rect(0, 0, 920, 610, "#f7fafb")
    label(26, 41, "IPVP-D v0.12   |   Когда можно доверять поиску", 26, True)
    label(26, 86, "21A   Решения в непрерывном потоке", 20, True)

    def bar(y, name, v, threshold=None, color="#087970"):
        label(27, y, name)
        rect(367, y - 14, 400, 15, "#dce7ef")
        if threshold is not None and threshold > v:
            color = "#b65419"
        if v:
            rect(367, y - 14, 400 * v, 15, color)
        if threshold is not None:
            rect(366 + 400 * threshold, y - 20, 2, 27, "#142c4d")
        label(793, y, ("%.1f%%" % (v * 100)).replace(".", ","), 17, True)

    for i, (name, key, goal) in enumerate(
        [
            ("Исправили неудачный поиск", "fix", 0.5),
            ("Верные предупреждения", "precision", 0.5),
            ("Заблокировали вредный опыт", "block", 0.7),
            ("Использовали полезный опыт", "keep", 0.75),
        ]
    ):
        bar(125 + 38 * i, name, a["rates"][key], goal)
    label(
        26,
        280,
        "Вертикальная черта показывает порог. Итоговый зачёт требовал прохождения каждой серии.",
        16,
    )
    label(26, 330, "21B   Доля точных первых обращений к памяти", 20, True)
    for i, (name, key) in enumerate(
        [
            ("Исправный исходный поиск", "original"),
            ("Сбой без адаптации", "stuck"),
            ("Перемешанное обучение", "shuffled"),
            ("После адаптации к сбою", "learned"),
            ("Возврат старых адресов", "rollback"),
        ]
    ):
        bar(
            370 + 38 * i,
            name,
            b[key]["hit"],
            color="#087970" if key == "learned" else "#607892",
        )
    label(
        26,
        575,
        "При возврате старых адресов веса заморожены. Скорость повторного обучения не проверялась.",
        16,
    )
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    Path("effects.svg").write_text(chart())
