# B-depth-19 · Повтор расчётов

[Вывод](README.md) · [Протокол](PROTOCOL.md) · [Этап 19](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-19)

Использованы Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, macOS arm64, по одному потоку BLAS. Оптимизацию Python включать нельзя, она отключает часть проверок. В другой среде возможны отличия последних разрядов. Команды выполняются из папки cycles/B-depth-19-20261230 ветки ipvp-b-depth-20261229. Требуются объекты веток main и ipvp-d-life-20261229 того же репозитория.

```sh
set -e
tmp=$(mktemp -d)
echo "$tmp"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 KMP_USE_SHM=0 PYTHONDONTWRITEBYTECODE=1
git show origin/main:parallel/20261230/round-19/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H19']
print(life['results']+':'+life['folder']+'/results')
PY
)
life="$tmp/life"
mkdir "$life"
for name in test test-weights test-graph confirm confirm-weights confirm-graph models
do
    git show "$src/$name.npz" > "$life/$name.npz"
done
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v
python3 -B audit19.py "$life" results
python3 -B graph19.py "$life" "$tmp/graph"
cmp graph/summary.json "$tmp/graph/summary.json"
python3 -B depth19.py "$life" "$tmp/repeat"
python3 -B - "$tmp/repeat" <<'PY'
from pathlib import Path
import numpy as np
import sys
a,b = Path('results'), Path(sys.argv[1])
assert sorted(p.name for p in a.iterdir())==sorted(p.name for p in b.iterdir())
n = 0
for p in sorted(a.iterdir()):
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
expected = Path('graph/predictions.npz')
actual = b.parent/'graph'/'predictions.npz'
with np.load(expected,allow_pickle=False) as x,np.load(actual,allow_pickle=False) as y:
    assert sorted(x.files)==sorted(y.files)
    for k in x.files:
        np.testing.assert_array_equal(x[k],y[k],strict=True)
    print(len(x.files),'arrays from the graph check identical')
PY
```

[22 теста](tests.log) используют только синтетику. Среди проверок порядок вариантов, неверный платёж, недоступность роста, поправка Холма, защитное правило, линии с повторными рекомендациями, ненаблюдаемая точность, сохранение старого навыка и перестановка узлов.

[Аудитор](audit19.py) не импортирует программу основного расчёта. Заново проходит по всем развилкам, проверяет тарифы и фактическую траекторию. Разброс трёх прогнозов вычисляет через сумму квадратов попарных разностей. При повторном расчёте потерь непосредственно подставляет выбранные действия. Тесты сверяет через scipy.stats.ttest_1samp, поправку Холма через все пересечения гипотез с локальным критерием Бонферрони. В повторной выборке индексирует целые линии. Вещественный допуск 10⁻¹² для массивов эффектов и 10⁻¹⁰ для чисел в CSV и JSON.

## Основные файлы

[summary.json](results/summary.json) содержит отдельный отчёт по test и confirm и общий зачёт passed. Внутри каждой панели main показывает сравнения с двумя обученными моделями, controls — сравнения с постоянными действиями. Величина mse_nodes или mse_scalar равна MSE соперника минус MSE полной модели. Величина gain_nodes или gain_scalar равна J соперника минус J полной модели при выборе прямых действий. Варианты vs_F и vs_G используют постоянные F и G на тех же входных состояниях. В каждой парной проверке mean — средняя разность, low и high — 95% интервал, p — исходное двустороннее значение, holm — скорректированное, series — средние четырёх серий, positive — число положительных линий.

В by_width приведены показатели отдельно для каждой модели на доступных развилках в целом, при ширине 3 и при ширине 6. Знаменатель точности precision — число советов G, полноты recall — число выгодных G. При нулевом знаменателе результат null. Для каждой доли draws — число определённых повторов при повторной выборке целых линий. Поле spread показывает среднее стандартное отклонение оценок внутри ансамбля. При рекомендации G сравниваются средний прогноз forecast_G и средняя наблюдаемая выгода actual_G. Поле gain — вклад группы в среднее преимущество над F по всем 512 решениям. Сумма вкладов ширин равна общему эффекту.

В таблицах lines_test.csv и lines_confirm.csv одна строка на линию. Для архивов effects_test.npz и effects_confirm.npz используйте NumPy с allow_pickle=False. Массив ids содержит пары из семени и номера линии, warm — прогрев, models — порядок моделей. В остальных массивах первые две оси соответствуют линиям и решениям.

- law, width, available и gap сохраняют закон, исходную ширину, доступность G и D = J_F − J_G. У недоступных действий gap равен нулю.
- У predictions третья ось различает модели, четвёртая — три члена ансамбля. У mean и spread третья ось также различает модели. Сохраняются в том числе прогнозы при ширине 9, где они не влияют на действия.
- У choice, sqerr и value третья ось различает модели. Величины равны совету расти, квадрату ошибки прогноза и выигрышу у F. При потолке ширины они обнулены.

## Отдельная проверка карты

[graph19.py](graph19.py) не импортирует симулятор. Для первой развилки исходные веса взяты из start, для следующих — из full предыдущей развилки. Проверяется совпадение входных и выходных весов, направленных рёбер и смещений узлов с параметрами D0. Для восстановления прогнозов скрипт убирает дополнение до девяти узлов, сначала применяет обученные матрицы каналов, затем передаёт сообщения по рёбрам. Сверяются обе выходные оценки каждого из трёх членов каждого ансамбля. Допуск 10⁻¹².

В первом вмешательстве обращается порядок активных узлов и обеих осей матрицы связей. Представленная сеть остаётся эквивалентной. Во втором вмешательстве меняется порядок обеих осей связей при фиксированных признаках узлов. Это искусственная подмена входа контроллера. Сохранённые потери альтернатив остаются прежними. Смена совета проверяет чувствительность, сама по себе она не доказывает полезность рёбер.

[Сводка](graph/summary.json) содержит максимальные расхождения начального расчёта и согласованной перестановки. Для подмены связей отдельно по доступным решениям и ширинам указаны число изменений среднего прогноза G свыше 10⁻¹², среднее абсолютное изменение, количество смен прямого совета и маршрута F/G/T, MSE и выигрыш у F. Выигрыш в этом файле усредняется только по указанной группе. В [архиве](graph/predictions.npz) ключи начинаются с test или confirm. Поля full, nodes и scalar — восстановленные оценки, joint и broken — две перестановки для full. Оси по порядку соответствуют линии, решению, члену ансамбля и двум альтернативам G и T по сравнению с F. Эта диагностика не влияет на основной зачёт.
