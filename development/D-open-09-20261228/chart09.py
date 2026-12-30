"""Descriptive means for matched exam worlds only."""

from pathlib import Path
import json
from statistics import mean


def render():
    data = json.loads(Path("exposure/summary.json").read_text())

    def aggregate(field, arm="main_exposure"):
        return mean(v[arm]["means"][field] for v in data.values())

    def pct(f):
        return f"{100*f:.1f}".replace(".", ",") + "%"

    navy = "#213448"
    teal = "#006D66"
    rust = "#AA431A"
    gray = "#536678"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="552" viewBox="0 0 1000 552">',
        '<rect width="1000" height="552" fill="#fafbfc"/><g font-family="Arial, sans-serif">',
    ]

    def label(x, y, t, size=15, color=navy, anchor="start", bold=False):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}">{t}</text>'
        )

    def line(x, y, x1, y1, color="#cbd6dc", width=1):
        out.append(
            f'<path d="M{x} {y} L{x1} {y1}" stroke="{color}" stroke-width="{width}"/>'
        )

    label(30, 40, "Когда сеть перестаёт пользоваться прежним прогнозом", 25, bold=True)
    label(
        30,
        68,
        "Доля блокировок на восьми отложенных объектах · 480 общих миров · шум 6%",
        16,
        gray,
    )
    label(35, 110, "Через 24 наблюдения после смены", 18, bold=True)
    for pos, name, col, arm in [
        (35, "Исходное обучение", gray, "main_original"),
        (520, "С возвращением объектов", teal, "main_exposure"),
    ]:
        label(pos, 145, name, 16, col, bold=True)
        for j, field in enumerate(("affected", "preserved")):
            v = aggregate("domain.24." + field, arm)
            y = 178 + j * 39
            label(pos, y + 5, ("Закон изменён", "Закон сохранён")[j])
            line(pos + 143, y, pos + 383, y, "#e3eaee", 15)
            line(pos + 143, y, pos + 143 + 240 * v, y, col, 15)
            label(pos + 453, y + 5, pct(v), 15, col, "end", True)
    line(35, 253, 962, 253)
    label(35, 289, "Что происходит при отмене изменения", 18, bold=True)
    label(35, 314, "Open 09B · только объекты, затронутые переменой", 15, gray)
    for f in (0, 0.5, 1.0):
        y = 478 - 135 * f
        line(95, y, 732, y)
        label(84, y + 5, str(int(100 * f)) + "%", 14, gray, "end")
    for t in (0, 8, 16, 24, 32, 40, 48):
        x = 95 + t * 13.25
        label(x, 502, str(t), 14, gray, "middle")
    out.append(
        '<path d="M413 328 V481" stroke="#718591" stroke-width="1.5" stroke-dasharray="4,4"/>'
    )
    for branch, name, col in [
        ("domain", "Перемена осталась", rust),
        ("return", "Старый закон вернулся", teal),
    ]:
        pts = []
        for t in (0, 8, 16, 24, 32, 40, 48):
            v = aggregate(f"{branch}.{t}.affected")
            x = 95 + t * 13.25
            y = 478 - 135 * v
            pts.append(f"{x},{y}")
            out.append(f'<circle cx="{x}" cy="{y}" r="3.5" fill="{col}"/>')
        out.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="3"/>'
        )
        label(750, y - 3, name, 15, col)
        label(750, y + 17, pct(v), 16, col, bold=True)
    label(
        410,
        533,
        "Наблюдения после смены. Ветви расходятся после шага 24.",
        15,
        gray,
        "middle",
    )
    return "\n".join(out + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    Path("scope.svg").write_text(render())
