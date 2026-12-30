"""Descriptive plot of paired worlds aligned to the hidden role change."""

import csv
from pathlib import Path


def chart():
    with open("profile.csv") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["offset"] != "entire"
            and r["policy"] == "online"
            and r["world"] == "swap"
        ]

    def x(t):
        return 70 + 5 * (16 + t)

    def y(v):
        return 312 - 216 * v

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="398" viewBox="0 0 960 398">',
        '<rect width="960" height="398" fill="#fafbfc"/>',
        '<g font-family="Arial, sans-serif" fill="#182e40" font-size="15">',
        '<text x="28" y="34" font-size="22" font-weight="bold">Как часто сеть выбирала два независимых канала</text>',
        '<rect x="150" y="96" width="400" height="216" fill="#e1edef"/>',
        '<text x="350" y="79" text-anchor="middle">Смена обоих каналов</text>',
        '<text x="730" y="79" text-anchor="middle">Возврат исходных ролей</text>',
    ]
    for i in range(5):
        h = y(i / 4)
        parts.append(
            f'<path d="M70 {h} H910" stroke="#bcc8cd"/><text x="60" y="{h+5}" text-anchor="end">{25*i}%</text>'
        )
    for t in (0, 40, 80, 120, 152):
        parts.append(f'<text x="{x(t)}" y="337" text-anchor="middle">{t}</text>')
    for t in (0, 80):
        parts.append(
            f'<path d="M{x(t)} 96 v216" stroke="#708892" stroke-dasharray="4,4"/>'
        )
    for seed, color, pos in [("155001", "#007572", 70), ("165001", "#ac461c", 250)]:
        pts = [
            (x(int(r["offset"]) + 4), y(float(r["independent_pair"])))
            for r in rows
            if r["training"] == seed
        ]
        points = " ".join(f"{a},{b:.2f}" for a, b in pts)
        parts.append(
            f'<polyline points="{points}" stroke="{color}" stroke-width="3" fill="none"/>'
        )
        for a, b in pts:
            parts.append(f'<circle cx="{a}" cy="{b:.2f}" r="3.6" fill="{color}"/>')
        parts.append(
            f'<path d="M{pos} 368 h26" stroke="{color}" stroke-width="4"/><text x="{pos+36}" y="373">Серия {seed}</text>'
        )
    parts.append(
        '<text x="910" y="373" text-anchor="end">Шаги от смены · средние за 8 шагов в 96 мирах</text></g></svg>'
    )
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    Path("adaptation.svg").write_text(chart())
