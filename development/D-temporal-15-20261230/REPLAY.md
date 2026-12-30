# D-temporal-15 · Повторение и проверка

[Вывод](README.md) · [Протокол](PROTOCOL.md) · [Общий опыт](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-15) · [Опись](SHA256SUMS)

## Команды

Запуск из корня полного клона IPVP на ветке ipvp-d-temporal-20261229. Для получения общих входов требуется доступ к коммиту [первичных данных Life-H15](https://github.com/Mitronomik/IPVP/tree/ipvp-d-life-20261229/imports/life-h15/20261230/results). При необходимости выполнить `git fetch origin main ipvp-d-life-20261229`. Для проверки самого симулятора среды и построения всех данных с нуля см. [общее воспроизведение](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-15/REPLAY.md).

Исходное окружение macOS arm64, Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3. Используйте Python без оптимизации. Числовые результаты на другой платформе могут незначительно отличаться из-за операций линейной алгебры. Команды создают новый временный каталог.

```sh
set -e
export KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tmp=$(mktemp -d)
echo "$tmp"
git show origin/main:parallel/20261230/round-15/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H15']
print(life['results']+':'+life['folder']+'/results')
PY
)
for name in train test
do
    git show "$src/$name.npz" > "$tmp/$name.npz"
done
cd development/D-temporal-15-20261230
LC_ALL=C shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v test_time15.py
python3 -B audit15.py "$tmp" results
python3 -B time15.py "$tmp" "$tmp/repeat"
python3 -B audit15.py "$tmp" "$tmp/repeat"
python3 -B export15.py "$tmp/repeat" > "$tmp/decisions.csv"
diff -u decisions.csv "$tmp/decisions.csv"
python3 -B diagnostic15.py "$tmp/repeat" > "$tmp/diagnostic.json"
diff -u diagnostic.json "$tmp/diagnostic.json"
diff -u results/summary.json "$tmp/repeat/summary.json"
python3 -B - "$tmp/repeat" <<'PY'
from pathlib import Path
import sys
import numpy as np
root = Path(sys.argv[1])
assert {f.name for f in Path("results").iterdir()}=={f.name for f in root.iterdir()}
for path in Path("results").glob("*.npz"):
    with np.load(path,allow_pickle=False) as a,np.load(root/path.name,allow_pickle=False) as b:
        assert sorted(a.files)==sorted(b.files)
        for k in a.files:
            np.testing.assert_array_equal(a[k],b[k],strict=True)
    print(path.name,"OK")
PY
```

[Независимый пересчёт](audit15.py) использует только файлы двух опытов, не импортирует симулятор или программу выбора. Проверяются SHA-256 исходных архивов, идентификаторы линий, общие префиксы, плата за действия, параметры и решения трёх нейронных политик для каждого из четырёх обучающих блоков. Веса регрессий получены методом наименьших квадратов на расширенной матрице. У исходного расчёта решаются нормальные уравнения. Аудитор дополнительно проверяет оптимальность порога, все решения, контрасты, поправки Холма и условия зачёта с численным допуском 10⁻¹⁰. Совпадение повторного запуска в той же среде проверяется отдельно, на всех элементах массивов и полных таблицах.

## Где найти данные

- [Сводка](results/summary.json) содержит описи входов, версии, разделы pair и all с исходами по контекстам, парам, методам, оценками проверок и покрытием. Поле passed относится к семейству с его порогами, practical требует также основной зачёт.
- Массивы model0.npz … model3.npz хранят mu, sd, случайные w и b, а также коэффициенты и константы каждого выхода для ordered, last и unordered. Преобразования и прогнозы определены [скриптом](time15.py).
- В [decisions.npz](results/decisions.npz) записаны seeds, x, предсказанные выигрыши scores с осями «модель, нейронный метод, линия, история, действие», а также средние current, old, mac и итоговая cost с осями «линия, история, действие». mac не содержит резерва селектора, cost включает его. Для pair и all решения по осям «линия, история, метод» идут в порядке ordered, last, unordered, swap, rule, затем постоянные действия данного меню. Суффикс _members обозначает индивидуальные рекомендации нейронных моделей, _rule содержит порог, левое и правое действие.
- [decisions.csv](decisions.csv) — производная выгрузка из архива по 240 строк на каждое меню. В history индексы 0…4 соответствуют таблице протокола. Варианты 0 = L, 1 = M, 2 = E, 3 = G. a0…a3 — отдельные рекомендации ordered. loss, gap, current, old и mac относятся к выбору ансамбля ordered, gap измеряется относительно лучшей доступной альтернативы в том же меню, mac включает резерв. cost_L…cost_G — полная средняя потеря действий, gain_M…gain_G — прогнозы выигрышей относительно L. Копии одной линии нельзя считать независимыми наблюдениями.
- [Диагностическая сводка](diagnostic.json) по [программе подсчёта](diagnostic15.py) создана после первичного расчёта. В матрицах строки — лучшие доступные действия, столбцы — действия ансамбля. Порядок задан в options.
