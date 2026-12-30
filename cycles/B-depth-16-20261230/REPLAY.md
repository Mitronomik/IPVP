# B-depth-16 · Повтор решения о второй пробе

[Основной отчёт](README.md) · [Протокол](PROTOCOL.md) · [Идентификаторы версий](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-16/studies.json) · [Общий запуск](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-16/REPLAY.md)

Выполнить из cycles/B-depth-16-20261230 в ветке ipvp-b-depth-20261229. Нужна полная копия IPVP, включая main и ветку Life. При необходимости обновить ссылки командой `git fetch origin main:refs/remotes/origin/main ipvp-d-life-20261229:refs/remotes/origin/ipvp-d-life-20261229`. Для исследования здесь нужны только две таблицы исходов Life-H16. Выгружаем их в отдельную папку из закреплённого коммита общих данных. На macOS arm64 использовались Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3. Оптимизацию Python не включать.

```sh
set -e
tmp=$(mktemp -d)
echo "$tmp"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 KMP_USE_SHM=0 PYTHONDONTWRITEBYTECODE=1
git show origin/main:parallel/20261230/round-16/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H16']
print(life['results']+':'+life['folder']+'/results')
PY
)
LIFE="$tmp/life"
mkdir "$LIFE"
for name in train test
do
    git show "$src/$name.npz" > "$LIFE/$name.npz"
done
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v test_depth16.py
python3 -B audit16.py "$LIFE" results
python3 -B diagnostic16.py "$LIFE" results > "$tmp/diagnostic.json"
diff -u diagnostic.json "$tmp/diagnostic.json"
python3 -B depth16.py "$LIFE" "$tmp/repeat"
python3 -B - "$tmp/repeat" <<'PY'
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

[Тесты](tests.log) используют только синтетические данные. [Аудитор](audit16.py) без импорта вычислительного кода переоценивает все регрессии методом расширенного МНК и проверяет каждое принятое решение. Для оценки перестановочной потери он явно перебирает все наборы из k контекстов среди восьми на каждой линии. Сверяет все интервалы, поправки, числа, оплату проверок, остаток для обновлений, разбиения линий, состав таблиц и хеши входов. Допуск вещественного пересчёта 10⁻¹⁰. При точном повторе требуем равенства форм, типов и значений всех массивов. В другом вычислительном окружении возможны различия округления.

## Где искать данные

- [Общая панель Life-H16](https://github.com/Mitronomik/IPVP/tree/ipvp-d-life-20261229/imports/life-h16/20261230/results). Загружаются x, probe, fees, seeds, current, old и mac. Для аудита дополнительно нужны steps.
- [models.npz](results/models.npz) содержит центр, масштаб, входные веса, линейный выход и смещение одиннадцати регрессоров. Две глубины × четыре удержанные группы, итоговая пара и решение о покупке.
- [crossfit.npz](results/crossfit.npz) содержит идентификаторы строк, прогнозы, фактические потери выбранных действий на удержанных группах, парные выигрыши повторов и решения табличного контроля.
- [orders.npz](results/orders.npz) содержит решения о заказе, первые прогнозы и идентификаторы. [actions.npz](results/actions.npz) хранит окончательные действия, где F обозначено нулём, G единицей. Оси — линия, контекст, множитель цены, срок. Порядки контекстов, цен и сроков записаны в [summary.json](results/summary.json).
- [scores.npz](results/scores.npz) содержит прогноз после двух проб, потери двух возможных действий и глубин по исходному тарифу, выигрыш повтора, вклад смены решения и потерю выбранного варианта. Стадии T, TT следуют в этом порядке.
- [lines.csv](results/lines.csv) хранит 96 парных вкладов в каждое сравнение. [panels.csv](results/panels.csv) содержит разбивку по контексту, цене и сроку. Поля good, bad, missed используют зону неопределённости ±10⁻⁵. Поля fg и gf показывают число изменений решения, improved и worsened сравнивают фактически оплаченные повторы с изначальным действием на той же стадии TT при допуске 10⁻¹⁰. Поля spent и revised в сумме дают gain, все три величины усреднены по всей группе с учётом нулевых вкладов остановок.
- [diagnostic.json](diagnostic.json) и [код разбора](diagnostic16.py) относятся к описательному анализу после результата. Значения repeat_value, retain_first и reconsider для каждой подгруппы выражены в расчёте на весь размер панели. Матрицы по чувствительности содержат по две строки и два столбца. Строки показывают отказ или покупку при первом условии, столбцы — при втором.
- В диагностике forecast_per_case и observed_per_case усреднены только внутри выделенной подгруппы. Поля useful считают выгоды свыше 0,00001. Оценки if_every_action_optimal используют минимум потерь по F/G на каждой стадии отдельно, рассчитанный по уже известному будущему. Эти сведения в решение сети не входят.
