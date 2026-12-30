# Воспроизведение B-depth-15

[Отчёт](README.md) · [Протокол](PROTOCOL.md) · [Общий реестр версий](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-15/studies.json) · [Опись](SHA256SUMS)

Нужны эта папка ветки ipvp-b-depth-20261229 и два входных архива train.npz и test.npz из [результатов Life-H15](https://github.com/Mitronomik/IPVP/tree/ipvp-d-life-20261229/imports/life-h15/20261230/results). Точные SHA указаны в общем реестре. Полная симуляция Life восстанавливается по инструкциям её ветки. Для проверки одного B-depth-15 достаточно передать путь к каталогу двух готовых архивов программы Life. Совпадение использованных массивов контролируется по SHA-256 в [сводке](results/summary.json).

Проверено на arm64, Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3. Использовать Python без оптимизации. Запуск из этой папки в оболочке с переменной LIFE, указывающей на каталог результатов Life-H15. Скрипты читают архивы без pickle. Выберите новый каталог для нового расчёта. Исходные данные не перезаписываются.

```sh
set -e
test -f "$LIFE/train.npz"
test -f "$LIFE/test.npz"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 KMP_USE_SHM=0 PYTHONDONTWRITEBYTECODE=1
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v test_depth15.py
python3 -B audit15.py "$LIFE" results
tmp=$(mktemp -d)
echo "$tmp"
python3 -B diagnostic15.py "$LIFE" results > "$tmp/diagnostic.json"
diff -u diagnostic.json "$tmp/diagnostic.json"
python3 -B depth15.py "$LIFE" "$tmp/results"
python3 -B - "$tmp/results" <<'PY'
from pathlib import Path
import numpy as np
import sys
a,b = Path('results'), Path(sys.argv[1])
assert sorted(p.name for p in a.iterdir())==sorted(p.name for p in b.iterdir())
n = 0
for p in a.iterdir():
    q = b/p.name
    if p.suffix=='.npz':
        with np.load(p,allow_pickle=False) as x,np.load(q,allow_pickle=False) as y:
            assert sorted(x.files)==sorted(y.files)
            for k in x.files:
                np.testing.assert_array_equal(x[k],y[k],strict=True)
                n += 1
    else:
        assert p.read_bytes()==q.read_bytes()
print(n,'arrays exactly equal, including dtype, shape and values')
print('CSV and JSON files identical')
PY
```

[Тесты](test_depth15.py) используют только синтетические данные. [Аудитор](audit15.py) читает исходные массивы без импорта исследовательской программы. Он восстанавливает параметры через расширенный метод наименьших квадратов и явно перебирает все размещения данного числа покупок по пяти контекстам. Проверяются пороги, стоимость, окна, статистика, все строки обеих таблиц и окончательные решения. Численный допуск 10⁻¹¹, дискретные решения должны совпадать точно. Новый расчёт на той же платформе дал полное совпадение 22 массивов, JSON и двух CSV. При смене библиотек линейной алгебры возможны различия округления.

## Форматы

- [Веса](results/model.npz) сохраняют центр и масштаб признаков, входные веса hidden, коэффициенты и сдвиг выходов coef и bias, а также таблицу действий simple. В ней оси идут по тарифам 0,1, 1, 16 и горизонтам 1, 6.
- [Решения](results/choices.npz) содержат seeds, x, pred, alt и pick. Порядок первых двух осей кроме seeds — 48 линий и 5 контекстов 000→0, 111→1, 110→0, 001→1, 111→0. Значения действий от 0 до 3 соответствуют L, M, E и G. В pred следующие оси идут по срокам и действиям, разности потерь измеряются относительно L при базовой цене. В alt хранится лучшее по прогнозу действие без E на каждом сроке. У pick две последние оси идут по тарифам и срокам.
- [Исходы](results/outcomes.npz) имеют оси как у pick. В truth добавлена последняя ось четырёх вариантов. В oracle положительное значение означает, что E лучше всех трёх оставшихся вариантов. Для каждой политики записана её фактическая средняя потеря за поколение. У permuted хранится математическое ожидание.
- [48 строк по линиям](results/lines.csv) показывают разности потерь всех восьми контролей относительно селектора. [Разбивка на 36 строк](results/panels.csv) содержит пять контекстов и общую оценку для каждой пары тарифа и срока. Поля good, bad, missed относятся к E по сравнению с лучшей фактической альтернативой. В [отдельном расчёте](diagnostic15.py) сопоставляются эта оценка и выгода покупки относительно собственного запасного действия без E. Выигрыш разложен на взвешенную ошибку текущего закона, взвешенную ошибку старого и расходы.
