"""Contributions of each missing question to Full's one-step advantage."""
import csv
from pathlib import Path
import sys


def text(x, y, value, size=17, weight=400, color="#143349", anchor="start"):
    print(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
          f'font-weight="{weight}" fill="{color}">{value}</text>')


def plot(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    print('<svg xmlns="http://www.w3.org/2000/svg" width="950" height="494" viewBox="0 0 950 494" '
          'role="img" aria-labelledby="title description" font-family="Arial, sans-serif">')
    print('<title id="title">Вклад отсутствующего вопроса в локальный выигрыш</title>')
    print('<desc id="description">Положительный вклад даёт только независимое измерение текущей причины.</desc>')
    print('<rect width="950" height="494" fill="white"/>')
    text(32, 38, "Какой запрос уменьшает потерю на том же шаге", 26, 700)
    text(32, 70, "Выигрыш относительно выбора из двух предложений на тех же историях, в миллионных долях J")
    print('<line x1="380" x2="380" y1="97" y2="418" stroke="#698297"/>')
    for i, group in enumerate(("test", "confirm")):
        text(32, 122+i*168, group.title(), 18, 700)
        for k, label in enumerate(("Повтор прибора", "Проверка архива", "Проверка настоящего")):
            values = [float(r["gain"]) for r in rows if r["panel"] == group and int(r["missing"]) == k]
            assert len(values) == 128
            v = sum(values)/len(values)*1e6
            dx = .68*v
            y = 154+i*168+39*k
            color = "#006c79" if v >= 0 else "#b24422"
            left = min(380, 380+dx)
            print(f'<rect x="{left}" y="{y-17}" width="{abs(dx)}" height="21" fill="{color}"/>')
            text(32, y, label)
            text(380+dx+(10 if dx >= 0 else -10), y, f"{v:+.1f}".replace(".", ",").replace("-", "−"),
                 17, 700, color, "start" if dx >= 0 else "end")
    text(32, 455, "Сумма трёх вкладов даёт средний выигрыш Full на всём окне от начала сбоя до конца.", 16)
    text(32, 479, "Для каждого вопроса учтены также случаи без запроса с нулевым вкладом.", 16)
    print("</svg>")


if __name__ == "__main__":
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit("python3 -B figure26.py DECOMPOSITION_CSV")
    plot(Path(sys.argv[1]))
