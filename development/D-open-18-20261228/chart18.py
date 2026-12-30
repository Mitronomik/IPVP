"""Generate charts from saved decisions and costs, without selecting runs."""

from pathlib import Path
import json


def chart():
    r = json.loads(Path("summary.json").read_text())["pooled"]["mixed"]
    a = json.loads(Path("diagnostics.json").read_text())["raw"]["all"]
    ink = "#182d42"
    teal = "#00695c"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="675" viewBox="0 0 1120 675">',
        "<title>IPVP-D v0.9. Проверка пропущенных вариантов и цена поиска</title>",
        '<rect width="1120" height="675" fill="#f3f6f7"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, t, size=17, c=ink, bold=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{c}" font-weight="{bold}">{t}</text>'
        )

    def rect(x, y, w, h, c):
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{c}"/>'
        )

    label(38, 46, "Когда расширенный поиск окупился", 30, ink, 700)
    label(
        38,
        79,
        "IPVP-D v0.9   /   30 жизней в смешанном потоке   /   Последние 12 участков",
        18,
    )
    rect(36, 105, 1048, 165, "white")
    label(
        60,
        141,
        f'Из {a["n"]} решений поиск мог заметно снизить ошибку в {a["useful"]} случаях',
        21,
        ink,
        700,
    )
    j = 60
    for cnt, color, name in [
        (a["initial_hits"], "#426483", "Случайные пробы"),
        (a["introduced_hits"], teal, "Добавил монитор"),
        (a["useful"] - a["hits"], "#a64b22", "Пропущено"),
    ]:
        width = round(994 * cnt / a["useful"], 2)
        rect(j, 165, width, 39, color)
        label(j + width / 2, 191, str(cnt), 20, "white", 700, "middle")
        label(j + width / 2, 233, name, 16, color, 700, "middle")
        j += width + 3
    label(38, 313, "Точность и затраты по стратегиям", 22, ink, 700)
    label(365, 353, "Ранняя MSE", 16)
    label(765, 353, "Доля бюджета за всю жизнь", 16)
    for i, (k, name) in enumerate(
        [
            ("narrow", "Только короткий поиск"),
            ("learn", "Обучаемый монитор"),
            ("full", "Всегда полный поиск"),
            ("heuristic", "Фиксированная эвристика"),
        ]
    ):
        y = 381 + 54 * i
        c = teal if k == "learn" else "#466683"
        label(39, y + 16, name, 17, c, 700 if k == "learn" else 400)
        for x, key, vmax, fmt in [
            (365, "early", 0.35, ".4f"),
            (765, "fraction", 0.20, ".2%"),
        ]:
            val = r[k][key]
            rect(x, y, 225, 19, "#dfe6eb")
            rect(x, y, round(225 * val / vmax, 2), 19, c)
            label(x + 240, y + 16, format(val, fmt).replace(".", ","), 16, c, 700)
    label(
        38,
        613,
        "Меньшие значения лучше. Ранняя MSE измеряется на первых 32 шагах после каждой смены.",
        16,
    )
    label(
        38,
        641,
        "Полезным считается снижение MSE минимум на 0,02 за шесть следующих команд. В расчёте нет шума отклика.",
        16,
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    Path("effects.svg").write_text(chart())
