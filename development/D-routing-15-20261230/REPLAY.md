# D-routing-15 · Проверка переноса на Life

[Отчёт](README.md) · [Протокол](PROTOCOL.md) · [Программа](route15.py) · [Опись](SHA256SUMS)

Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, macOS arm64. Обычный режим Python с включёнными проверками. Программы читают два файла другого исследования. Входы опубликованы в [Life-H15](https://github.com/Mitronomik/IPVP/tree/ipvp-d-life-20261229/imports/life-h15/20261230/results). Старая программа маршрутизации и архивы предыдущих этапов не нужны. При другом порядке вычислений линейной алгебры возможны небольшие различия округления.

Из каталога development/D-routing-15-20261230 своей ветки в полной копии IPVP выполнить следующие команды. Результаты эксперимента в репозитории сохраняются. Нужен объект Life, указанный в [общей описи](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-15/studies.json). Для обычной копии со всеми ветками ниже сначала выбирается объект, добавивший test.npz. Для проверки конкретной ревизии можно подставить идентификатор из описи. Если объект отсутствует, выполните `git fetch origin ipvp-d-life-20261229:refs/remotes/origin/ipvp-d-life-20261229`.

```sh
set -e
export KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=$(mktemp -d)
echo "$base"
ref=$(git log -1 --format=%H --diff-filter=A origin/ipvp-d-life-20261229 -- ':(top)imports/life-h15/20261230/results/test.npz')
test -n "$ref"
for part in train test
do
    git show "$ref:imports/life-h15/20261230/results/$part.npz" > "$base/$part.npz"
done
python3 -B -m unittest -v test_route15.py
python3 -B audit15.py "$base" results
python3 -B decompose15.py results > "$base/decomposition.json"
diff -u decomposition.json "$base/decomposition.json"
python3 -B route15.py "$base" "$base/repeat"
python3 -B - "$base/repeat" <<'PY'
from pathlib import Path
import sys
import numpy as np
old,new = Path('results'),Path(sys.argv[1])
assert {p.name for p in old.iterdir()}=={p.name for p in new.iterdir()}
for p in old.iterdir():
    q = new/p.name
    if p.suffix=='.npz':
        with np.load(p,allow_pickle=False) as a,np.load(q,allow_pickle=False) as b:
            assert set(a.files)==set(b.files)
            for k in a.files:
                np.testing.assert_array_equal(a[k],b[k],strict=True)
    else:
        assert p.read_bytes()==q.read_bytes()
print('OK')
PY
```

[Тесты](tests.log) используют только синтетические данные. В одной проверке из экзаменационного файла полностью убираются поля с исходами и сравниваются все решения. [Аудитор](audit15.py) читает общие входы и записи ветки отдельно от основной программы. Веса проверяет через дополненную прямоугольную систему с разложением по сингулярным значениям. Выбор из прогнозов сверяет с расходами каждого действия, среднее по перестановкам считает полным перебором. Для статистики использует scipy.stats.ttest_1samp. Допуск численной сверки 10⁻¹⁰, для сумм MAC перестановок 10⁻⁸. Числа действий и назначения сравниваются точно. Аудитор проверяет расчёты на выходах Life, обучение исходной рекуррентной модели проверяется в её собственной ветке.

## Как читать архив

- [frozen.npz](results/frozen.npz) сохраняется до чтения экзаменационных потерь. В train_ids и test_ids записаны тройки из семени исходного состояния, номера линии и семени продолжения. Порядок четырёх обученных моделей совпадает с порядком seeds. В center, scale, w хранятся стандартизация и матрицы случайного слоя. В gain, freq, linear последняя строка каждого выхода — свободный член. В extra записан индекс дополнительного действия узкого меню, в fixed — лучшего постоянного действия на обучении.
- В scores размером 4×3×48×5×4 оси модели, типа выхода (выгода, частота, линейный прогноз), линии, сценария и действия. В decisions размером 7×4×48×5 оси политики, модели, линии и сценария. Кодирование действий от 0 до 3 соответствует learn, memory, experience, grow.
- [outcomes.npz](results/outcomes.npz) содержит усреднённые за шесть поколений текущую ошибку current, старую ошибку old, MAC с платой и резервом mac и общую потерю loss. Оси линии, сценария и действия. [Сводка](results/summary.json) содержит порядок политик, показатели по контекстам и моделям, частоты действий, проверки покрытия, 48 парных значений каждого сравнения и результаты статистических проверок.

[Дополнительное разложение](decompose15.py) использует только результаты этого опыта. В [его выходе](decomposition.json) приведены матрица совпадений, частоты победителей по сценариям и вклады текущей ошибки, старой ошибки и платы в различия политик. Это описание после первичного расчёта без новых проверок гипотез.

[Схема всех экспериментов и общий запуск](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-15).
