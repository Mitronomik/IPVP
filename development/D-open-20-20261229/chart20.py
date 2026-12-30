"""Generate a descriptive comparison from the published summaries."""

from pathlib import Path
import json
from xml.etree import ElementTree as ET


def chart():
    a = json.loads(Path("summary.json").read_text())
    c = json.loads(Path("complement/summary.json").read_text())
    svg = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 920 538", role="img"
    )
    ET.SubElement(svg, "title").text = "Пропуски v0.10 и проверка новых сочетаний в 20C"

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

    rect(0, 0, 920, 538, "#f7fafb")
    label(26, 41, "Когда поиск находит нужную программу", 26, True)
    label(26, 85, "20B   Сколько из 101 прежнего пропуска удалось исправить", 20, True)
    rows = [
        ("Глобальный рейтинг", "global"),
        ("Обученный рейтинг", "learned"),
        ("Обычная корреляция", "frozen"),
    ]

    def bar(y, name, v, n, learned):
        label(27, y, name)
        rect(320, y - 14, 445, 15, "#e0e8ef")
        if v:
            rect(320, y - 14, 445 * v / n, 15, "#04756c" if learned else "#597593")
        label(790, y, str(v) + " / " + str(n), 17, True)

    for i, (name, key) in enumerate(rows):
        bar(
            129 + i * 36,
            name,
            a["history"]["missed"][key]["hits"],
            101,
            key == "learned",
        )
    label(26, 243, "20C   Строго подтверждённые комбинации на новых парах", 20, True)
    for i, (name, key) in enumerate(
        [
            ("Обычная корреляция", "frozen"),
            ("Перемешанное обучение", "shuffled"),
            ("Обучение по вкладу", "learned"),
            ("Поиск по остатку", "residual"),
        ]
    ):
        bar(
            287 + i * 36,
            name,
            round(c["pooled"]["pair"][key]["strict"] * 720),
            720,
            key == "learned",
        )
    label(
        26,
        446,
        "В 20B проверялось попадание точной записи в тройку при известном начале окна.",
        16,
    )
    label(
        26,
        475,
        "В 20C требовались обе записи с верными входами и снижение ошибки минимум на 0,02",
        16,
    )
    label(
        26,
        501,
        "относительно лучшего одиночного графа тройки. Итоги объединяют три серии.",
        16,
    )
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    Path("effects.svg").write_text(chart())
