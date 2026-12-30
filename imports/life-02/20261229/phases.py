"""Exploratory temporal decomposition of paired E. Reads only the frozen NPZs."""

from pathlib import Path
import json
import life02 as L
from life02 import np


def get(seed, i):
    data, w, _ = L.read(Path("raw") / f"{seed}-{i:02}.npz")
    return w[1:], np.array([e["mse"] for e in data["events"]]).mean(axis=2)


widths, err = map(np.stack, zip(*(get(s, i) for s, i in L.RUNS)))
v = L.MODES.index("v02")
gap = err[:, :, v] - err[:, :, 0]
out = dict(modes=L.MODES, parts={})
for name, sl in [
    ("1-12", slice(0, 12)),
    ("13-24", slice(12, 24)),
    ("25-100", slice(24, None)),
]:
    out["parts"][name] = dict(
        mean_E=err[:, sl, :].mean(axis=(0, 1)).tolist(),
        contribution=float(gap[:, sl].sum() / gap.size),
        share=float(gap[:, sl].sum() / gap.sum()),
    )
assert abs(sum(x["contribution"] for x in out["parts"].values()) - gap.mean()) < 1e-12
out["widths"] = widths.mean(axis=0).tolist()
out["gap"] = gap.mean(axis=0).tolist()
print(json.dumps(out["parts"], indent=1))
Path("results/phases.json").write_text(json.dumps(out, indent=2) + "\n")

# All marked coordinates correspond to the same 100 completed generations.
ink = "#162f45"
muted = "#536c7d"
teal = "#00766c"
amber = "#af4a15"
grid = "#d5e0e5"
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="760" viewBox="0 0 1040 760" role="img">',
    "<title>Рост сети и разность ошибок в 100 поколениях</title>",
    '<rect width="1040" height="760" fill="white"/>',
    '<g font-family="Arial, sans-serif">',
]


def label(x, y, t, size=16, color=ink, weight=400, anchor="start"):
    svg.append(
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{weight}">{t}</text>'
    )


def line(x, y, x2, y2, c=grid, w=1):
    svg.append(
        f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>'
    )


def X(g):
    return 102 + (g - 1) * 8.6


def plot(vals, Y, color):
    points = " ".join(f"{X(i+1):.2f},{Y(val):.3f}" for i, val in enumerate(vals))
    svg.append(
        f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round"/>'
    )


def yn(y):
    return 347 - (y - 3) * 20


def ye(y):
    return 627 - y * 4000


label(
    44,
    40,
    "IPVP-D    /    LIFE 0.2      •      48 ЛИНИЙ      •      100 ПОКОЛЕНИЙ",
    15,
    teal,
    700,
)
label(44, 82, "Когда появляется разрыв в точности", 32, ink, 700)
label(44, 131, "Среднее число скрытых нейронов", 21, ink, 700)
for a, c, name in [(605, amber, "Life 0.1"), (775, teal, "Life 0.2")]:
    line(a, 124, a + 30, 124, c, 4)
    label(a + 39, 131, name, 18, c, 700)
for i in [13, 37, 61, 85]:
    for y, h in [(167, 180), (467, 200)]:
        svg.append(
            f'<rect x="{X(i)-4.3}" y="{y}" width="103.2" height="{h}" fill="#eef3f6"/>'
        )
for tick in [3, 6, 9, 12]:
    line(102, yn(tick), X(100), yn(tick))
    label(85, yn(tick) + 5, str(tick), 15, muted, anchor="end")
for j, c in [(0, amber), (v, teal)]:
    plot(widths[:, :, j].mean(axis=0), yn, c)
    val = widths[:, -1, j].mean()
    label(967, yn(val) + 6, f"{val:.2f}".replace(".", ","), 17, c, 700)
label(44, 415, "Разность среднеквадратичных ошибок", 21, ink, 700)
label(
    44,
    442,
    "Life 0.2 минус Life 0.1. Выше нуля — у версии 0.2 ошибка больше.",
    16,
    muted,
)
for tick in [-0.01, 0, 0.01, 0.02, 0.03, 0.04]:
    line(
        102,
        ye(tick),
        X(100),
        ye(tick),
        muted if tick == 0 else grid,
        1.4 if tick == 0 else 1,
    )
    label(85, ye(tick) + 5, f"{tick:.2f}".replace(".", ","), 15, muted, anchor="end")
plot(gap.mean(axis=0), ye, teal)
for tick in [1, 12, 24, 36, 48, 60, 72, 84, 96, 100]:
    for y in [373, 693]:
        label(X(tick), y, str(tick), 14, muted, anchor="middle")
label(
    44,
    734,
    "По горизонтали — поколение. Серым выделено обучение на сложном законе. Оба экзамена имеют равный вес.",
    15,
    muted,
)
svg.append("</g></svg>")
Path("results/phases.svg").write_text("\n".join(svg) + "\n")
