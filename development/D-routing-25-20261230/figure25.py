"""Descriptive transition matrix for the paired first-conflict comparison."""
from pathlib import Path
import sys
import numpy as np


def transitions(root, panel, onset):
    with np.load(root / (panel+".npz"), allow_pickle=False) as archive:
        # Only the second choice of Full on the s-th task is shown.
        cue, sensor = [archive[k][:, :4, onset] for k in ("cue", "sensor")]
        choices = archive["check"][:, :4, onset, 0]
        np.testing.assert_array_equal(cue[:, :2], cue[:, 2:])
        include = (sensor[:, :2] == cue[:, :2]) & (sensor[:, 2:] != cue[:, 2:])
        counts = np.zeros((3, 3), int)
        np.add.at(counts, (choices[:, :2][include], choices[:, 2:][include]), 1)
        return counts


def label(x, y, value, size=16, color="#143349", weight=400, anchor="middle"):
    print(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
          f'font-weight="{weight}" fill="{color}">{value}</text>')


def grid(matrix, x, name):
    n = matrix.sum()
    label(x+232, 115, f"{name} · {n} пар", 20, weight=700)
    label(x+292, 152, "Конфликт", 16, weight=700)
    label(x+116, 182, "Согласие", 16, weight=700, anchor="end")
    for j, k in enumerate(("Повтор", "Архив", "Текущее")):
        label(x+182+110*j, 182, k)
        label(x+116, 234+68*j, k, anchor="end")
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            h = np.sqrt(count/max(n, 1))
            ink = "#143349" if h < .52 else "#ffffff"
            box = (240, 246, 249)
            deep = (0, 90, 112)
            color = "#" + "".join(f"{round(a+(b-a)*h):02x}" for a, b in zip(box, deep))
            xx = x+130+110*j
            yy = 195+68*i
            print(f'<rect x="{xx}" y="{yy}" width="104" height="62" rx="4" fill="{color}"/>')
            label(xx+52, yy+40, count, 26, ink, 700 if h >= .5 else 400)


def plot(path):
    print('<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="484" viewBox="0 0 1020 484" '
          'role="img" aria-labelledby="title description" font-family="Arial, sans-serif">')
    print('<title id="title">Вторая проверка на первом шаге сбоя</title>')
    print('<desc id="description">Число пар с одинаковой историей и разным показанием датчика.</desc>')
    print('<rect width="1020" height="484" fill="white"/>')
    label(32, 40, "Как меняется вторая проверка при конфликте на шаге s", 26, weight=700, anchor="start")
    label(32, 72, "В строках выбор Full при согласии, в столбцах — при конфликте на том же шаге.", 18, anchor="start")
    grid(transitions(path, "test", 1), 18, "Test")
    grid(transitions(path, "confirm", 2), 510, "Confirm")
    label(32, 432, "В ячейках число пар. Чем темнее цвет, тем выше доля от всех пар панели.", 16, anchor="start")
    label(32, 460, "Архив и текущее состояние проверяются независимо. Повтор сохраняет смещение первого датчика.",
          16, anchor="start")
    print("</svg>")


if __name__ == "__main__":
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit("python3 -B figure25.py LIFE_RESULTS")
    plot(Path(sys.argv[1]))
