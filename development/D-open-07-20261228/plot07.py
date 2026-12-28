"""Plot descriptive trajectories, with equal weights for all three fits."""

from pathlib import Path
import json
from statistics import mean
from streams import SEEDS


def svg():
    data = json.loads(Path("derived/summary.json").read_text())
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="420" viewBox="0 0 1000 420">',
        '<rect width="1000" height="420" fill="#fafbfc"/>',
        '<g font-family="Arial,sans-serif" fill="#213044" font-size="15">',
        '<text x="30" y="38" font-size="23" font-weight="bold">Точность прогноза после скрытой смены закона</text>',
    ]
    for i, series in enumerate(("main", "shift")):
        x0 = 65 + 480 * i
        title = ["Равноудалённые законы · шум 6%", "Случайные законы · шум 12%"][i]
        out.append(f'<text x="{x0}" y="80" font-size="18">{title}</text>')

        def x(t):
            return x0 + t * 4.25

        def y(p):
            return 320 - (p - 0.5) * 422

        out.append(f'<rect x="{x0}" y="109" width="102" height="211" fill="#e1edef"/>')
        for v in range(50, 101, 10):
            h = y(v / 100)
            out.append(
                f'<path d="M{x0} {h} h408" stroke="#bcc8cd"/><text x="{x0-7}" y="{h+5}" text-anchor="end">{v}%</text>'
            )
        for t in (0, 24, 48, 72, 96):
            out.append(f'<text x="{x(t)}" y="344" text-anchor="middle">{t}</text>')
        for j, (policy, targets, color, label) in enumerate(
            [
                ("bank", "AB", "#006f65", "Возврат с памятью"),
                ("erase", "AB", "#ab4717", "Возврат после удаления"),
                ("bank", "D", "#6955a3", "Новый закон"),
            ]
        ):
            pts = []
            for t in range(0, 96, 8):
                p = mean(
                    data[f"{s}_{series}"]["means"][policy][f"{a}_bin{t}"]
                    for s in SEEDS
                    for a in targets
                )
                pts.append(f"{x(t+4)},{y(p):.2f}")
            points = " ".join(pts)
            dash = ["", 'stroke-dasharray="8,4"', 'stroke-dasharray="2,4"'][j]
            out.append(
                f'<polyline points="{points}" stroke="{color}" stroke-width="3.5" {dash} fill="none"/>'
            )
            if not i:
                pos = [60, 330, 640][j]
                out.append(
                    f'<path d="M{pos} 395 h36" stroke="{color}" stroke-width="4" {dash}/><text x="{pos+43}" y="400">{label}</text>'
                )
    out.append(
        '<text x="500" y="370" text-anchor="middle" fill="#4a6078">Шаги от смены · средние за 8 шагов · выделены первые 24</text></g></svg>'
    )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    Path("derived/recall.svg").write_text(svg())
