# B-depth-17 · Как проверить результаты переноса весов

[Результат](README.md) · [Протокол](PROTOCOL.md) · [Общий этап](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-17) · [Закреплённые версии](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-17/studies.json)

Проверялось на Python 3.12.10 с NumPy 2.1.3, SciPy 1.15.3, macOS arm64, по одному потоку BLAS. Оптимизацию Python не включать. В другой среде возможны отличия последних разрядов. Команды выполняются из папки cycles/B-depth-17-20261230 ветки ipvp-b-depth-20261229. Нужна полная копия IPVP с объектами главной ветки и ветки Life. При необходимости получите их командой `git fetch origin main:refs/remotes/origin/main ipvp-d-life-20261229:refs/remotes/origin/ipvp-d-life-20261229`.

```sh
set -e
tmp=$(mktemp -d)
echo "$tmp"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 KMP_USE_SHM=0 PYTHONDONTWRITEBYTECODE=1
git show origin/main:parallel/20261230/round-17/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H17']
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
python3 -B audit17.py "$life" results
python3 -B replay_states.py "$life" "$tmp/d0.py"
python3 -B diagnostic17.py "$life" > "$tmp/diagnostic.json"
cmp diagnostic.json "$tmp/diagnostic.json"
python3 -B depth17.py "$life" "$tmp/repeat"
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

[Тесты](tests.log) используют только синтетические данные. [Аудитор](audit17.py) заново обходит журнал в явных циклах и проверяет состав линий, действие и расходы первого поколения, стоимость каждой альтернативы и все числа в таблицах. Интервалы и p пересчитаны через scipy.stats. Поправка Холма восстановлена через закрытое тестирование всех пересечений гипотез с локальной поправкой Бонферрони. Вещественный допуск 10⁻¹⁰.

[Физический повтор](replay_states.py) читает D0 после сверки контрольной суммы и использует оттуда мир, инициализацию и шаг градиента. Построение мутации, прямой проход, проба, выбор F/G, наследование, расписание обучения и расчёт расходов реализованы отдельно от симулятора Life-H17. Для первого поколения дополнительно проверены SHA-256 физических параметров трёх выбранных продолжений direct, reset и full, точное совпадение исходных и выбранных полных весов, соответствие проб и ошибок при допуске 10⁻¹². Восстановлены обе выборки Life-H17 для проверки вычислений первой развилки. Статистика B-depth-17 по протоколу использует только набор test.

## Чтение результатов

- [Сводка](results/summary.json) хранит оценки и условия зачёта. Матрица transitions имеет строки по исходному решению direct и столбцы по выбору после T. Порядок в каждой оси — F, G.
- [Парные эффекты](results/effects.npz) читаются через NumPy с allow_pickle=False. ids — пара из семени и номера линии, width — исходная ширина, law — закон первой развилки, before и after — действие до и после пробы, 0 для F, 1 для G. У прочих полей первая ось соответствует линиям, вторая — четырём поколениям.
- [Таблица по линиям](results/lines.csv) усредняет каждое поле за четыре поколения. late — эффект переноса в четвёртом поколении. [Динамика](results/trajectory.csv) содержит средние по поколениям в целом и отдельно по ширине, закону и выбранному действию. wins и losses показывают число линий, где конкретное поколение выиграло или проиграло от сохранения весов при том же действии после T.
- fixed_F и fixed_G — эффект сохранения весов против сброса для каждого фиксированного действия на всех линиях. carry — при фактическом выборе после T. contrib_F и contrib_G в сумме дают carry, их значения при другом действии равны нулю. current, old и expense — три слагаемых carry с коэффициентами общей потери.
- switch — вклад смены решения до учёта платы. trial — влияние расхода на T вместе с изменением доступного числа рабочих обновлений при том же действии. switch + trial + carry = vs_direct. vs_fixed сравнивает наследование после пробы с F без пробы в панели. inherit_loss — абсолютная потеря при выбранном действии с наследованием.

[Описательный расчёт](diagnostic17.py) после просмотра результатов отдельно приведён в [diagnostic.json](diagnostic.json). Он читает два набора Life-H17, не меняет критерии и показывает потери при фиксированном действии, преимущество G над F при каждом из двух режимов и числа обновлений по ширине. В work_steps оси идут в порядке план, действие, поколение. Планы — без пробы, со сбросом и с наследованием. Действия — F и G.

Перезапуск depth17.py на исходном test.npz должен точно воспроизводить значения, типы и размерности массивов и содержимое CSV и JSON. Это проверка вычислений на тех же данных.
