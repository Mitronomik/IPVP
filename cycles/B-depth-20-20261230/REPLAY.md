# B-depth-20 · Воспроизведение

[Итог](README.md) · [Протокол](PROTOCOL.md) · [Контроль по направлению](CONTROLS.md) · [Усиленная проверка q2](RULE.md) · [Общий этап](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-20)

Использованы Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, macOS arm64, по одному потоку BLAS. Оптимизацию Python включать нельзя, она отключает часть проверок. В другой среде возможны отличия последних разрядов. Команды выполняются из папки cycles/B-depth-20-20261230 ветки ipvp-b-depth-20261229. Требуются объекты веток main и ipvp-d-life-20261229 того же репозитория.

```sh
set -e
tmp=$(mktemp -d)
echo "$tmp"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 KMP_USE_SHM=0 PYTHONDONTWRITEBYTECODE=1
git show origin/main:parallel/20261230/round-20/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H20']
print(life['results']+':'+life['folder']+'/results')
PY
)
life="$tmp/life"
mkdir "$life"
for name in test test-raw confirm confirm-raw models
do
    git show "$src/$name.npz" > "$life/$name.npz"
done
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v
python3 -B audit20.py "$life" results
python3 -B nodes20.py "$life"
python3 -B controls20.py "$life" "$tmp/controls"
python3 -B depth20.py "$life" "$tmp/results"
python3 -B - "$tmp" <<'PY'
from pathlib import Path
import numpy as np
import sys
for name in ['results','controls']:
    a,b = Path(name),Path(sys.argv[1])/name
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
    print(name,n,'arrays, CSV and JSON files identical')
PY
```

[Тесты](tests.log) используют только синтетику. Среди проверок порядок вариантов, идентичность ветвей при фактической оплате, маска отсутствующих узлов, порог 0,60, поправка Холма, точность адреса при отказе от починки, пустое подмножество выборов и исправность механизма временного выключения узлов.

## Независимый пересчёт

[Аудитор](audit20.py) не импортирует программу основного расчёта. Заново проходит по всем эпизодам и проверяет решения и тарифы. Вычисляет статистику через scipy.stats.ttest_1samp, поправку Холма через все пересечения гипотез с локальным критерием Бонферрони. Вещественный допуск 2 × 10⁻⁷ для массивов эффектов и 10⁻¹⁰ для чисел в CSV и JSON.

[Проверка адресов](nodes20.py) восстанавливает здоровые вклады в точке тревоги по исходным параметрам A, C и b и поданному входу. Независимо вычисляет предложения трёх указателей и действия исходного порогового режима q2. [Контрольный расчёт](controls20.py) заново выполняет выключение каждого нейрона в D0 при нулевом начальном скрытом состоянии, проверяет карту, локализацию по направлению и последствия замены адреса. Оба расчёта обходятся без импорта симулятора или модели Life.

## Основные файлы

[summary.json](results/summary.json) содержит отдельный отчёт по test и confirm и общий зачёт passed. Внутри каждой панели main показывает сравнения full с двумя вариантами доступа к карте. В controls даны сравнения средней потери полной политики с обязательной проверкой q1 против невмешательства и решения без новых измерений. Для каждой парной проверки mean — средняя разность, low и high — 95% интервал, p — исходное двустороннее значение, holm — скорректированное, series — средние четырёх серий, positive — число положительных линий.

[test.csv](results/test.csv) и [confirm.csv](results/confirm.csv) содержат парные разности по линиям. В [test.npz](results/test.npz) и [confirm.npz](results/confirm.npz) оси — линия, история внутри тройки, эпизод. У показателей с четвёртой осью вариант задаётся полем models. Метки cause 0, 1, 2 означают внутренний сбой, канал управления и внешний сдвиг. Поле target содержит потенциальный индекс узла с нуля, общий для тройки. node — предложенный индекс, norm_node — индекс по наибольшей норме изменения эффекта. diagnosis — наиболее вероятная причина. brier — квадрат ошибки вероятности SELF. natural показывает, где полная политика сама выбирала q1. action 0 означает отказ, 1…6 — починку узла с индексом на единицу меньше номера действия, 7 и 8 — коррекцию канала и модели мира. J включает все цены. chosen_mse — будущая MSE до прибавления платы. decline и blind — потери двух контрольных действий.

## Отдельные расчёты

[controls/summary.json](controls/summary.json), [controls/test.npz](controls/test.npz) и [controls/confirm.npz](controls/confirm.npz) относятся к дополнительной диагностике. Оси временных данных те же. replay содержит физически пересчитанную карту. В angle_C и angle_contrib сохранены длины нормированной поперечной составляющей по исходящему столбцу и здоровому вкладу соответственно. Отсутствующие узлы отмечены значением 2, чтобы исключить их при поиске минимума на интервале от 0 до 1. Вариант policy выполняет свободный выбор полной сети. full, nomap и shuffle в этом разборе используют обязательный q1. Суффиксы angle_C, angle_contrib и norm меняют только указатель узла при исходном решении чинить нейрон. q2 и q2_angle — исходное пороговое правило и замена его адресной части по здоровому вкладу. Величина not_better_than_decline считает правильно выбранные починки узла без выигрыша у отказа при одинаковой оплате диагностики.

## Разложение потерь после открытия результатов

Эти описательные показатели добавлены после просмотра основных таблиц. Команды используют переменную life из инструкции выше.

```sh
python3 -B - "$life" <<'PY'
from pathlib import Path
import numpy as np
import sys
for p in ('test.npz','confirm.npz'):
    with np.load(Path(sys.argv[1])/p,allow_pickle=False) as d, np.load(Path('results')/p,allow_pickle=False) as f:
        blind = d['modes'].tolist().index('blind')
        assert not d['action'][...,blind].any()
        np.testing.assert_array_equal(d['dprob'][...,0,:],d['dprob'][...,2,:])
        chosen = f['action'][...,0]
        exact = (f['cause']==0)&(chosen==f['target'][:,None,:]+1)
        gain = f['decline']-f['chosen_mse'][...,0]
        net = gain-.00025*(chosen!=0)
        fee = d['tariff'][:,None,:,1]
        np.testing.assert_allclose(net-fee,f['decline']-f['J'][...,0],rtol=0.,atol=1.e-12)
        print(p,'correct restorations',exact.sum(),'no MSE gain',(gain[exact]<=0).sum(),
              'no gain with repair fee',(net[exact]<=0).sum())
        print('mean gain before q1 fee',net.mean(),'mean q1 fee',fee.mean())
PY
```
