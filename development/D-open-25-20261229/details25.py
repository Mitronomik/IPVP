"""Descriptive comparisons, not primary tests."""

import csv
import json
import numpy as np
import xml.etree.ElementTree as ET
from audit25 import write
from trial25 import JOBS, METHODS


def details():
    with open("arms.csv") as f:
        arms = list(csv.DictReader(f))
    x = np.array(
        [
            [
                float(r["primary"])
                for r in arms
                if r["world"] == "C" and r["policy"] == m
            ]
            for m in METHODS
        ]
    )
    out = dict(medians=np.median(x, axis=1).tolist(), wins=(x[0] < x).sum(1).tolist())
    out["largest_short"] = [
        dict(seed=JOBS[i], short=x[1, i], long=x[0, i]) for i in np.argsort(x[1])[-2:]
    ]
    with open("forks.csv") as f:
        rows = list(csv.DictReader(f))
    for label in "CTDBFR*":
        cases = []
        for seed in JOBS:
            for name in "CTDBFR":
                if label not in ("*", name):
                    continue
                choices = [
                    r
                    for r in rows
                    if r["case"] == name
                    and int(r["seed"]) == seed
                    and int(r["step"]) >= 0
                ]
                if choices:
                    cases.append(choices)
        scores = np.array(
            [
                [next(float(r["mse"]) for r in z if r["action"] == r[m]) for z in cases]
                for m in ("long", "short", "wait")
            ]
        )
        best = np.array([min(float(r["mse"]) for r in z) for z in cases])
        out[label] = dict(
            n=len(cases),
            mean=scores.mean(1).tolist(),
            best=float(best.mean()),
            ties_count=(scores == best).sum(1).tolist(),
            alternatives=sum(map(len, cases)),
        )
    write("diagnostics.json", json.dumps(out, indent=2, allow_nan=False) + "\n")
    return x, out


def plot(x):
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="428" viewBox="0 0 1000 428" role="img" aria-labelledby="title desc">',
        '<title id="title">Парная разность ошибок в тридцати жизнях</title>',
        '<desc id="desc">Две крупные ошибки одношагового прогноза во второй серии заметно увеличили средний выигрыш длинного горизонта.</desc>',
        '<rect width="1000" height="428" rx="14" fill="#f7f9fc"/><g font-family="Arial, sans-serif" fill="#1e3046">',
    ]

    def label(x, y, size, msg, anchor="start", bold=400):
        s.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{bold}">{msg}</text>'
        )

    def line(x, y, end, v, color="#ccd5df", width=1):
        s.append(
            f'<line x1="{x}" y1="{y}" x2="{end}" y2="{v}" stroke="{color}" stroke-width="{width}"/>'
        )

    label(32, 39, 24, "В каких жизнях помог прогноз на 48 запросов", bold=700)
    label(32, 69, 16, "Первичная ошибка при горизонте 1 минус ошибка при горизонте 48")
    for v in (-0.05, 0, 0.05, 0.10, 0.15, 0.20, 0.25):
        y = 310 - 830 * v
        line(95, y, 969, y, "#708399" if v == 0 else "#dce3ec", 2 if v == 0 else 1)
        label(83, y + 5, 13, f"{v:.2f}".replace(".", ","), "end")
    for i, d in enumerate(x[1] - x[0]):
        px = 108 + 28 * i + 11 * (i // 10)
        py = 310 - 830 * d
        color = "#02796b" if d > 0 else "#b54323"
        line(px, 310, px, py, color, 16)
        s.append(
            f'<circle cx="{px}" cy="{py}" r="3" fill="{color}"><title>{JOBS[i]} · {d:+.5f}</title></circle>'
        )
        if d > 0.1:
            label(px, py - 10, 12, str(JOBS[i]), "middle")
    for i in range(3):
        label(234 + 291 * i, 371, 15, f"Серия {i+1}", "middle", 700)
    label(
        32,
        404,
        15,
        "Выше нуля точнее горизонт 48 (16 жизней). Ниже нуля точнее горизонт 1 (14 жизней).",
    )
    s.append("</g></svg>")
    text = "\n".join(s) + "\n"
    ET.fromstring(text)
    write("effects.svg", text)


if __name__ == "__main__":
    x, out = details()
    print(out)
    plot(x)
