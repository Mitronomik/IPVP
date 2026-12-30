"""Primary loss chart. All seeds, original scale."""

from pathlib import Path
import csv
import xml.etree.ElementTree as ET
from audit26 import write


def plot():
    with Path("arms.csv").open() as file:
        data = {
            (int(row["seed"]), row["policy"]): float(row["primary"])
            for row in csv.DictReader(file)
        }
    seeds = sorted(set(k[0] for k in data))
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="498" viewBox="0 0 1000 498" role="img" aria-labelledby="title desc">',
        '<title id="title">Риск крупных ошибок</title><desc id="desc">Первичная ошибка в каждой из тридцати жизней. Порог 0,08 пересечён шесть раз у v0.17 и ни разу у v0.16 и правила ожидания.</desc>',
        '<rect width="1000" height="498" rx="14" fill="#f7f9fc"/><g font-family="Arial, sans-serif" fill="#152d47">',
    ]

    def label(x, y, size, msg, anchor="start", bold=400):
        s.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{bold}">{msg}</text>'
        )

    def line(x, y, end, v, color="#ccd5df", width=1):
        s.append(
            f'<line x1="{x}" y1="{y}" x2="{end}" y2="{v}" stroke="{color}" stroke-width="{width}"/>'
        )

    label(32, 40, 25, "Крупные ошибки возникли во всех трёх сериях", bold=700)
    label(32, 70, 16, "Первичная средняя квадратичная ошибка по жизням. Меньше лучше.")
    colors = ["#bc481d", "#2354ad", "#087f6c"]
    for i, name in enumerate(("v0.17", "v0.16", "Ожидание с проверками")):
        x = 36 + i * 156
        line(x, 101, x + 22, 101, colors[i], 6)
        label(x + 30, 106, 16, name)
    line(747, 101, 769, 101, "#9f2939", 2)
    label(777, 106, 16, "Порог провала 0,08")
    for v in (0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24):
        y = 402 - 1050 * v
        line(
            87, y, 961, y, "#9f2939" if v == 0.08 else "#d7dfe9", 2 if v == 0.08 else 1
        )
        label(75, y + 5, 14, f"{v:.2f}".replace(".", ","), "end")
    for i, seed in enumerate(seeds):
        x = 103 + 28 * i + 16 * (i // 10)
        for k, m in enumerate(("self", "v16", "wait")):
            d = data[seed, m]
            y = 402 - 1050 * d
            px = x + (k - 1) * 7
            line(px, 402, px, y, colors[k], 5)
            if d >= 0.08:
                label(px, y - 9, 12, str(seed), "middle")
        label(x, 425, 12, str(i % 10 + 1), "middle")
    for i in range(3):
        label(229 + 296 * i, 464, 16, f"Серия {i+1}", "middle", 700)
    s.append("</g></svg>")
    text = "\n".join(s) + "\n"
    ET.fromstring(text)
    write("risk.svg", text)


if __name__ == "__main__":
    plot()
