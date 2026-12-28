"""Descriptive plot of the structural experiment. Equal weight per life."""

import numpy as np
from pathlib import Path
from life10 import KEYS, MODES, SEEDS


def data():
    entries = []
    for seed in SEEDS:
        with np.load(f"life/{seed}.npz") as f:
            entries.append(f["rows"])
    return np.concatenate(entries).mean(0)


def render():
    z = data()
    navy = "#172f44"
    muted = "#52677b"
    teal = "#006e67"
    rust = "#b14b20"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="498" viewBox="0 0 1040 498">',
        '<rect width="1040" height="498" fill="#fafbfc"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, size=15, color=navy, anchor="start", bold=False):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{t}</text>'
        )

    def line(x, y, x1, y1, color="#cbd6dc", width=1):
        out.append(
            f'<path d="M{x} {y} L{x1} {y1}" stroke="{color}" stroke-width="{width}"/>'
        )

    label(
        30, 38, "IPVP-D v0.1 · изменение архитектуры и ошибка прогноза", 24, bold=True
    )
    label(
        30,
        69,
        "Средние 48 запусков на условие. В каждом блоке сеть получает до трёх дополнительных наблюдений.",
        16,
        muted,
    )
    for j in (0, 1):
        x0 = 78 + 510 * j
        label(
            x0,
            116,
            ["Скрытые узлы модели мира", "Ошибка в нелинейном мире · log(1 + 20 MSE)"][
                j
            ],
            18,
            bold=True,
        )
        scale = 32 if j == 0 else 1.2

        def height(v):
            return (
                218 * v / scale
                if j == 0
                else 218 * np.log1p(v / 0.05) / np.log1p(scale / 0.05)
            )

        for val in [0, 8, 16, 24, 32] if j == 0 else [0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.2]:
            y = 363 - height(val)
            line(x0, y, x0 + 402, y)
            label(x0 - 9, y + 5, str(val).replace(".", ","), 14, muted, "end")
        for t in (1, 4, 8, 12, 16):
            label(x0 + 402 * (t - 1) / 15, 387, str(t), 14, muted, "middle")
        if not j:
            variants = [
                ("integrated", 0, "Линейный мир", muted),
                ("integrated", 1, "Нелинейный мир", teal),
            ]
        else:
            variants = [
                ("integrated", 1, "v0.1", teal),
                ("fixed16", 1, "16 узлов", muted),
                ("heuristic", 1, "Эвристика", rust),
            ]
        for idx, (mode, kind, name, col) in enumerate(variants):
            v = z[kind, :, MODES.index(mode), KEYS.index("after" if j == 0 else "exam")]
            assert max(v) <= scale
            pts = " ".join(
                f"{x0+402*t/15:.2f},{363-height(p):.2f}" for t, p in enumerate(v)
            )
            out.append(
                f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="3"/>'
            )
            x = x0 + idx * (215 if j == 0 else 131)
            line(x, 421, x + 22, 421, col, 3)
            label(x + 30, 426, name, 15, col)
    label(
        520,
        469,
        "По горизонтали – последовательные блоки наблюдений. Ниже MSE означает более точный прогноз.",
        15,
        muted,
        "middle",
    )
    return "\n".join(out + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    Path("derived/trajectory.svg").write_text(render())
