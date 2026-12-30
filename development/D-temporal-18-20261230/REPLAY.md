# Воспроизведение D-temporal-18

[Результат](README.md) · [Протокол](PROTOCOL.md) · [Общий запуск и исследования этапа](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-18)

Проверено на Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, macOS arm64. Оставить проверки assert включёнными. Начальная папка — корень IPVP в ветке ipvp-d-temporal-20261229. Потребуются объекты Git веток main и ipvp-d-life-20261229. При необходимости выполните `git fetch origin main ipvp-d-life-20261229`. Для пересчёта по сохранённым данным обучение не требуется.

```sh
set -e
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
echo "$tmp"
git show origin/main:parallel/20261230/round-18/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H18']
print(life['results']+':'+life['folder']+'/results')
PY
)
for k in test confirm test-signals confirm-signals test-weights confirm-weights models
do
    git show "$src/$k.npz" > "$tmp/$k.npz"
done
git show ae8b42e089c5888a982ea41ac5952cc432d2f04f:imports/life-02/20261229/D-open/development/D-20261228-01/d0.py > "$tmp/d0.py"
cd development/D-temporal-18-20261230
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v test_time18.py
python3 -B audit18.py "$tmp" results
python3 -B time18.py "$tmp" "$tmp/repeat"
python3 -B audit18.py "$tmp" "$tmp/repeat"
python3 -B memory18.py "$tmp" "$tmp/memory.json"
python3 -B probe18.py "$tmp" "$tmp"
python3 -B diagnostic18.py "$tmp" "$tmp/repeat" "$tmp/check"
cmp cases.csv "$tmp/check/cases.csv"
cmp diagnostic.json "$tmp/check/diagnostic.json"
cmp memory.json "$tmp/memory.json"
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
print('Summary, diagnostic report, memory report and cases.csv matched exactly')
PY
```

[Код анализа](time18.py) использует только test.npz и confirm.npz. [Независимый пересчёт](audit18.py) заново собирает локальные потери из панели альтернатив, сверяет переходы, цены и охват, проверяет все числовые массивы до точного совпадения. Он считает интервалы и двусторонние p отдельными функциями SciPy и сверяет поля JSON с абсолютным допуском 10⁻¹² и относительным 10⁻¹⁰. Сами интервалы обычные, поправка Холма применяется к p.

[Проверка чтения](memory18.py) использует также сохранённые веса models.npz и сигналы test-signals.npz и confirm-signals.npz. По завершённым наблюдениям и действиям она восстанавливает записи, отдельно вычисляет внимание и прогноз после вмешательства. Допуски для чисел 2 × 10⁻¹², действия должны совпасть точно. Для повторной T в локальной копии воспроизводится итоговое решение из измерений пробы. Если после маскирования контроллер впервые в этой паре заказывает T, проверка использует готовый выбор panel_act из Life. Для такого случая результаты пробных измерений в архиве сигналов Full отсутствуют. Для всех таких решений [отдельная проверка](probe18.py) восстанавливает D0 из весов Full перед развилкой, исполняет обе пробы заново, вычисляет выбор по весам контроллера и точно сверяет обе MSE за четыре поколения. Все программы проверки работают без импорта Life и повторного обучения контроллера.

## Состав данных

- [Сводка](results/summary.json) содержит флаги primary, practical и passed, контрольные суммы входных архивов и разделы test и confirm. Внутри каждой выборки приведены основные и дополнительные сравнения, численность групп, охват, проверка прежнего навыка и показатели шести траекторий.
- [Парные наблюдения](results/paired.npz) имеют префиксы test_ и confirm_. Для каждой выборки ids задаёт 128 пар «серия, линия», law содержит законы четырёх решений, action — маршрут и действие каждой политики, loss — потерю решения. Порядок политик задаёт modes. age хранит возраст последней доступной T в решениях. Ноль означает отсутствие такой T. В local_action и local_loss идут Full и Mask, при нулевом возрасте обе ячейки заполнены техническими нулями. В gain хранятся преимущества Full по четырём решениям, в paired — их средние по линии. Порядок сравнений задаёт contrasts.
- [Таблица](cases.csv) содержит 1 024 строки, по одной на решение. Нумерация решений начинается с нуля. Поля route кодируют F, G, T как 0, 1, 2. Поля act кодируют F, G как 0, 1. mac суммирует расходы четырёх поколений, loss усредняет потери этих поколений. probe_at указывает номер последней предыдущей T в Full, age — её возраст, same_law — совпадение закона тогда и сейчас, eligible — доступность роста. При отсутствии прошлой T эти поля и поля локального контроля пусты, вклад mask_gain нулевой.
- [Диагностика](diagnostic.json) раскладывает преимущества на взвешенные вклады двух MSE и стоимости. В first_trial пять чисел соответствуют первой T на решениях от нуля до трёх и отсутствию T. В routes и actions строки относятся к Full, столбцы к Mask на развилках после T до потолка ширины. Поле mask_changes группирует различающиеся решения по парам «маршрут-действие» до и после маскирования, share — вклад группы в среднюю разность по всем 512 решениям выборки. В full_to_blank строки соответствуют маршрутам Full, столбцы — Blank. Данные собирает [diagnostic18.py](diagnostic18.py).
- [Сверка памяти](memory.json) показывает число восстановленных решений и локальных подмен. В full_attention для каждого из двух запросов приведены средние доли внимания к записям старше одного решения, самой свежей записи и пустому адресу на развилках, где доступны как минимум две записи и рост. Веса внимания сами по себе не доказывают влияние на действия.

[Основной запуск](run.log) · [Тесты](tests.log) · [Аудит](audit.log) · [Новые пробы](probe.log) · [Повтор](replay.log) · [Опись](SHA256SUMS)
