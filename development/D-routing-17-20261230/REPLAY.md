# D-routing-17 · Как проверить расчёт

[Итоги](README.md) · [План](PROTOCOL.md) · [Код](route17.py) · [Опись](SHA256SUMS)

Запускайте из каталога development/D-routing-17-20261230 в полном клоне IPVP c объектами origin/main и origin/ipvp-d-life-20261229. При необходимости получите их через `git fetch origin`. Путь к первичным данным берётся из [сводной описи](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-17/studies.json). Проверялось на Python 3.12.10 с NumPy 2.1.3, SciPy 1.15.3, macOS arm64, без флагов оптимизации Python.

```sh
set -e
export KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=$(mktemp -d)
echo "$base"
git show origin/main:parallel/20261230/round-17/studies.json > "$base/studies.json"
python3 -B - "$base" <<'PY'
from pathlib import Path
import json,sys,subprocess
root = Path(sys.argv[1])
life, = [v for v in json.loads((root/'studies.json').read_text()) if v['id']=='Life-H17']
obj = life['results']+':'+life['folder']+'/results/test.npz'
(root/'test.npz').write_bytes(subprocess.check_output(['git','show',obj]))
PY
python3 -B -m unittest -v
python3 -B audit17.py "$base" results
python3 -B route17.py "$base" "$base/repeat"
cmp results/paired.csv "$base/repeat/paired.csv"
cmp results/summary.json "$base/repeat/summary.json"
python3 -B divergence.py "$base" > "$base/diagnostic.json"
cmp diagnostic.json "$base/diagnostic.json"
```

[Независимый расчёт](audit17.py) проверяет по одной развилке все 3 840 действий шести режимов, ограничения ширины, порядок решений, число обновлений, тарифы, покрытие и распределение расходов. Статистика восстанавливается через scipy.stats.ttest_1samp и векторную поправку Холма с абсолютным допуском 10⁻¹⁰ для вещественных чисел. Выбор действий, целочисленные значения и логические флаги сверяются точно. [20 тестов](tests.log) на синтетике включают подмену тарифов, несовпадение общего старта, нарушение верхнего предела и искажение сводных чисел. [Повтор](replay.log) сравнивает оба файла results побайтно.

D-routing-17 использует для расчёта только архив test.npz основной выборки Life-H17. Источник содержит оценки до и после поправки, выбранные маршруты, фактическое обучение и экзаменационные расходы. Собственный аудит Life отдельно проверяет обучение выходных регрессоров и восстановление последовательных поправок.

- В [paired.csv](results/paired.csv) каждая строка задаёт независимую линию в порядке seed и line. Префикс late обозначает разность на развилках 4 и 5, all — на всех пяти. Знак положителен при преимуществе full. Сохранены исходные доли потери без умножения на тысячу.
- В [summary.json](results/summary.json) для каждого сравнения указаны разность, границы, p до и после коррекции, средние по сериям и число линий с положительной и отрицательной разностью. В contributions три компонента в порядке текущая ошибка, прежняя ошибка, плата. В first_difference индекс 0 соответствует отсутствию смены маршрута, индексы 1…5 первой развилке расхождения. В by_fork столбцы идут в порядке F, G, T. В after_T даны итоговые F и G после пробы, включая обязательную первую. Ширины в final_widths идут от 3 до 12 с шагом 3.
- [Дополнительный расчёт](divergence.py) проверяет общую предысторию до первого различия с frozen и lag. В [diagnostic.json](diagnostic.json) ключ T/F означает пробу в full и сохранение ширины без пробы в конкурирующем режиме. Сравниваются доступная награда на этом шаге, потеря по экзамену этой развилки и средняя потеря всей траектории. Доли overall_contribution суммируются до парной разности по всем линиям, так как совпадающие траектории дают нулевой вклад.
