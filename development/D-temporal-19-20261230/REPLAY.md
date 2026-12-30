# Воспроизведение D-temporal-19

[Результат](README.md) · [Протокол](PROTOCOL.md) · [Общий запуск H19](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-19)

Для пересчёта по сохранённым данным нужны NumPy и SciPy. Проверено на Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, macOS arm64. Оставить проверки assert включёнными. Начальная папка — корень IPVP в ветке ipvp-d-temporal-20261229. Потребуются объекты Git веток main и ipvp-d-life-20261229. При необходимости выполните `git fetch origin main ipvp-d-life-20261229`.

```sh
set -e
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
echo "$tmp"
git show origin/main:parallel/20261230/round-19/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H19']
print(life['results']+':'+life['folder']+'/results')
PY
)
for k in test confirm test-moves confirm-moves test-weights confirm-weights test-graph confirm-graph models
do
    git show "$src/$k.npz" > "$tmp/$k.npz"
done
cd development/D-temporal-19-20261230
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v test_time19.py
python3 -B audit19.py "$tmp" results
python3 -B replay_moves19.py "$tmp"
python3 -B time19.py "$tmp" "$tmp/repeat"
python3 -B audit19.py "$tmp" "$tmp/repeat"
python3 -B diagnostic19.py "$tmp" "$tmp/repeat" "$tmp/check"
cmp cases.csv "$tmp/check/cases.csv"
cmp diagnostic.json "$tmp/check/diagnostic.json"
cmp results/summary.json "$tmp/repeat/summary.json"
python3 -B - "$tmp/repeat" <<'PY'
from pathlib import Path
import sys
import numpy as np
root = Path(sys.argv[1])
orig = Path('results')
assert {f.name for f in orig.iterdir()}=={f.name for f in root.iterdir()}
with np.load(orig/'paired.npz',allow_pickle=False) as a,np.load(root/'paired.npz',allow_pickle=False) as b:
    assert set(a.files)==set(b.files)
    for key in a.files:
        np.testing.assert_array_equal(a[key],b[key],strict=True)
    print(len(a.files),'arrays matched exactly')
print('Summary, diagnostic report and cases.csv matched exactly')
PY
```

[Код анализа](time19.py) использует test.npz, confirm.npz и соответствующие архивы с суффиксом -moves. [Независимый пересчёт](audit19.py) определяет команды по сохранённым прогнозам, вычисляет фактические потери и парные разности, проверяет численные массивы до точного совпадения. Он считает интервалы и двусторонние p отдельными функциями SciPy и сверяет поля JSON с абсолютным допуском 10⁻¹² и относительным 10⁻¹⁰. Сами интервалы обычные, поправка Холма применяется к p.

[Проверка движений](replay_moves19.py) дополнительно читает модели, веса рабочей сети и её датчики в файлах с суффиксами -weights и -graph. Программа восстанавливает скрытые ориентации, законы среды, 12 калибровочных движений и 24 диагностические последовательности для вычисления признаков графа. Затем по весам D0 и замороженным моделям она воспроизводит все прогнозы движения, выбор команд и последствия пяти возможных команд из каждого достигнутого состояния. Для чисел с плавающей точкой относительный и абсолютный допуски 3 × 10⁻¹². Все решения должны совпасть точно. Проверки работают без импорта Life и без повторного обучения.

## Состав данных

- [Сводка](results/summary.json) содержит флаги primary, practical и passed, контрольные суммы входных архивов и разделы test и confirm. Внутри каждой выборки приведены основные main и дополнительные controls сравнения, охват coverage и показатели режимов profile. Порядок режимов указан в modes, порядок сравнений в contrasts.
- [Парные наблюдения](results/paired.npz) имеют префиксы test_ и confirm_. Для каждой выборки ids задаёт 128 пар «серия, линия», law и motor содержат закон и ориентацию при четырёх решениях. Остальные показатели, кроме gain, имеют оси «линия, решение, режим». Поле loss усредняет квадрат расстояния до цели после каждого движения. initial и final используют только первое и четвёртое движения. forecast — квадрат ошибки прогноза по всем пяти командам на первом движении. regret — превышение квадрата расстояния над минимумом по всем фактическим вариантам из текущего состояния. different — число задач из четырёх с отличием первой команды от Full. В gain хранятся восемь парных разностей по линиям.
- [Таблица](cases.csv) содержит 1 024 строки, по одной на решение. Нумерация решений начинается с нуля. Коды команд 0…4 соответствуют покою, +x, −x, +y, −y. В каждом поле actions четыре последовательности по четыре команды в порядке исполнения, разделённые вертикальной чертой. Признаки смены закона и ориентации отсутствуют при первом решении.
- [Диагностика](diagnostic.json) содержит средние квадраты расстояния по шагам distance, частоты команд choices, число отклонений от лучшей доступной команды по шагам suboptimal. Поле stale_minus_full разделяет решения по смене закона и ориентации, 1 означает смену. В этих описательных ячейках усредняются решения. В основном анализе равный вес имеют линии. Данные собирает [diagnostic19.py](diagnostic19.py).

[Основной запуск](run.log) · [Тесты](tests.log) · [Аудит](audit.log) · [Движения](moves.log) · [Повтор](replay.log) · [Опись](SHA256SUMS)
