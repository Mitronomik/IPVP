# B-depth-18 · Повтор расчётов

[Вывод](README.md) · [Протокол](PROTOCOL.md) · [Этап 18](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-18)

Использованы Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, macOS arm64, по одному потоку BLAS. Оптимизацию Python включать нельзя, она отключает часть проверок. В другой среде возможны отличия последних разрядов. Команды выполняются из папки cycles/B-depth-18-20261230 ветки ipvp-b-depth-20261229. Требуются объекты веток main и ipvp-d-life-20261229 того же репозитория.

```sh
set -e
tmp=$(mktemp -d)
echo "$tmp"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 KMP_USE_SHM=0 PYTHONDONTWRITEBYTECODE=1
git show origin/main:parallel/20261230/round-18/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H18']
print(life['results']+':'+life['folder']+'/results')
PY
)
life="$tmp/life"
mkdir "$life"
for name in test test-weights test-signals confirm confirm-weights confirm-signals
do
    git show "$src/$name.npz" > "$life/$name.npz"
done
git show 7c6e4d9253779f2cab2ffcafcf4b895805c2f8f2:imports/life-02/20261229/D-open/development/D-20261228-01/d0.py > "$tmp/d0.py"
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v
python3 -B audit18.py "$life" results
python3 -B replay_states.py "$life" "$tmp/d0.py"
python3 -B diagnostic18.py "$life" results > "$tmp/diagnostic.json"
cmp diagnostic.json "$tmp/diagnostic.json"
python3 -B depth18.py "$life" "$tmp/repeat"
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
PY
```

[20 тестов](tests.log) используют только синтетические данные. Проверяют знаки, недоступные действия, равенства, исчезновение эффекта к концу продолжения, смешение с шириной сети, ошибку на старом законе и обнаружение внесённых повреждений.

[Независимый аудит](audit18.py) не импортирует программу основного расчёта. Он заново читает оба источника, обходит каждую из четырёх альтернатив в каждой развилке и проверяет тарифы, допуски, преемственность ширины и соответствие фактическому журналу full. Для контроля времени решения усредняет разности при подстановке советов из всех других и собственной развилок той же линии и ширины. Для статистического контроля пересчитывает тесты через scipy.stats.ttest_1samp и проверяет поправку Холма через все пересечения гипотез с локальным критерием Бонферрони. Вещественный допуск 10⁻¹² на массивы эффектов и 10⁻¹⁰ на числа в CSV и JSON. Это проверка вычислений на тех же траекториях.

Отдельно [выборочный повтор физических состояний](replay_states.py) использует фиксированный D0 после проверки SHA-256. Из D0 заимствуются генератор мира, начальные веса и шаг градиента. Прямой проход, расширение, проба, перенос весов, тарифы, рабочие обновления и экзамены восстановлены отдельно от Life-H18. В каждой панели до просмотра результатов выбраны линии 0–3 первой серии, 8–11 второй, 16–19 третьей и 24–27 четвёртой. У каждой серии охвачены обе исходные ширины и оба прогрева. С нуля восстанавливаем 32 сети и все доступные альтернативы в 128 их развилках. Для перехода к следующей точке берём записанный выбор full. Контроллеры повторно не обучаем. Сравнение весов после прогрева и каждого развёртывания точное, сравнение ошибок с допуском 10⁻¹². [Журнал повтора](states.log) не влияет на статистические критерии.

## Состав выгрузки

Два набора с суффиксами test и confirm используют одну схему. Для чтения NPZ в NumPy укажите allow_pickle=False.

- [summary.json](results/summary.json) содержит отдельный отчёт по каждому набору, контрольную сумму исходного архива input_sha256 и общий результат passed. Внутри наборов main и controls показывают основные сравнения и проверку выбора момента, old — среднюю MSE старого закона в поколениях 3–4. В полях primary и practical записано выполнение соответствующих критериев. В каждом сравнении mean — средний выигрыш, low и high — 95% интервал, p — исходная двусторонняя вероятность, holm — скорректированное значение, series — средние четырёх серий, positive — число линий с положительной разностью.
- effects содержит ids с парой «семя, номер линии» и warm с длиной прогрева. У law, width, available, grow и rates две оси по линиям и четырём решениям. Закон относится к текущей развилке, ширина измерена до действия. available означает доступность роста, grow — его рекомендацию, rates — долю рекомендаций при той же ширине и линии. У scores последняя ось хранит прогнозы для F и G, при недоступном выборе значения обнулены.
- У остальных массивов effects третья ось соответствует четырём поколениям продолжения. loss_F, loss_G, loss_pick — фактические потери при F, G и следовании совету. При потолке у всех трёх используется F. growth — выигрыш G против F, vs_F и vs_G — выигрыш совета у указанных альтернатив, timing — выигрыш у перестановки.
- В таблицах lines_test.csv и lines_confirm.csv одна строка на линию после усреднения четырёх решений и поколений продолжения. У столбцов с окончанием _late учтены поколения 3 и 4. В таблицах trajectory_test.csv и trajectory_confirm.csv одна строка на группу и поколение. all включает все развилки, eligible только допустимые для роста. Подгруппы по совету, ширине и прогреву также ограничены допустимыми развилками. Подгруппы служат для описания, состав развилок зависит от поведения full.

Отдельная [диагностика](diagnostic18.py) вне критериев зачёта разлагает выигрыш у F. В [diagnostic.json](diagnostic.json) opportunity — сумма положительных D, captured — её использованная часть, missed — упущенная часть, cost — сумма потерь от ошибочных G. Все суммы делятся на 512 развилок панели, включая нулевой вклад недоступных действий. Вклады ширин складываются. Для локального правила plateau после первой развилки рекомендуем G при наблюдавшемся прогрессе меньше 0,001 и доступности G. Входные состояния те же, что у full. Это другое сравнение, чем применение plateau ко всей жизни. ranking_auc — доля пар, где у выгодного G преимущество G над F по прогнозу больше, чем у невыгодного G. Равные прогнозы дают половину балла, отсутствие одного класса даёт null. Оценка описательная, без проверки значимости. Пары из одной линии зависимы.
