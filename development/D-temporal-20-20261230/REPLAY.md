# Воспроизведение D-temporal-20

[Результат](README.md) · [Протокол](PROTOCOL.md) · [Общий этап](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-20)

Для пересчёта по сохранённым данным нужны NumPy и SciPy. Проверено на Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, macOS arm64. Оставить проверки assert включёнными. Начальная папка — корень IPVP в ветке ipvp-d-temporal-20261229. Потребуются объекты Git веток main и ipvp-d-life-20261229. При необходимости выполните `git fetch origin main ipvp-d-life-20261229`.

```sh
set -e
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
echo "$tmp"
git show origin/main:parallel/20261230/round-20/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H20']
print(life['results']+':'+life['folder']+'/results')
PY
)
for k in test confirm test-raw confirm-raw models
do
    git show "$src/$k.npz" > "$tmp/$k.npz"
done
cd development/D-temporal-20-20261230
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v test_time20.py
python3 -B audit20.py "$tmp" results
python3 -B replay_memory20.py "$tmp"
python3 -B time20.py "$tmp" "$tmp/repeat"
python3 -B audit20.py "$tmp" "$tmp/repeat"
mkdir "$tmp/check"
python3 -B diagnostic20.py "$tmp" "$tmp/repeat" "$tmp/check"
cmp cases.csv "$tmp/check/cases.csv"
cmp diagnostic.json "$tmp/check/diagnostic.json"
cmp results/summary.json "$tmp/repeat/summary.json"
python3 -B - "$tmp/repeat/paired.npz" <<'PY'
import sys,numpy as np
with np.load('results/paired.npz',allow_pickle=False) as a,np.load(sys.argv[1],allow_pickle=False) as b:
    assert sorted(a.files)==sorted(b.files)
    for k in a.files:
        np.testing.assert_array_equal(a[k],b[k],strict=True)
    print(len(a.files),'arrays matched')
PY
```

## Пересчёт памяти

[Независимый пересчёт](replay_memory20.py) последовательно восстанавливает вход из наблюдаемого сигнала, уровней шума, ширины и предыдущего отклика. Сначала пересчитываются прогнозы стоимости и маршрут по весам. Для каждого возможного испытания отдельно проверяются распределения причин со сведениями прошлого и без них, выбор узла по сохранённому предложению и пороговое решение. До первого опыта и у NoHistory при отсутствии покупки q0 три причины имеют одинаковые входы. Прогнозы должны совпасть в пределах численного допуска, классы — точно.

Только после расчёта текущего решения исходная причина участвует в физической сверке отложенного наблюдения. При обратной команде изменение канала управления вносит отрицательное смещение до tanh, дрейф мира сохраняет положительный знак множителя, а внутреннее изменение не меняет внешнего сигнала. Из этого наблюдения и сохранённого шума восстанавливается проекция на предыдущий вектор ошибки для следующего шага. Программа не импортирует Life-H20, повторно не обучает веса, не проверяет формирование узловой карты или сети адресации узла. Проверка причинного порядка распространяется на записанные экзаменационные события.

## Архив данных

- [Сводка](results/summary.json) содержит SHA-256 исходных архивов, фактическое покрытие и критерии test и confirm по отдельности. В controls последние две проверки содержат прибавку 0,00025. В unshifted_J приведены разности без допуска, положительный знак соответствует меньшей потере Full.
- [Парные массивы](results/paired.npz) с префиксами test и confirm. Внутри каждого набора три истории по четыре происшествия на линию. Последняя ось для режимов идёт в порядке Full, Stale и NoHistory. В разностях accuracy_gain и cost_gain она представляет два сравнения с Full в порядке Stale, NoHistory. Значения kind равны 0 при возврате первой причины в точке 3, 1 при повторе второй и 2 при возникновении третьей. Поля contrast_ содержат по 128 парных разностей, для возвращения первой причины — 48.
- [Таблица](cases.csv) содержит 3 072 происшествия на двух выборках. Нумерация линий, историй и времени начинается с нуля. Коды причины и диагноза — 0 внутренняя сеть, 1 управление, 2 мир. Поле previous пустое при первом происшествии. Код q равен 0 при пропуске пробы, 1 при обращении к функциональной карте, 2 при обратной команде и 3 при нейтральной. Код действия 0 означает отказ, 1…6 — адрес узла, 7 — восстановление управления, 8 — коррекцию прогноза мира. Поле repair_key задаёт адрес вмешательства из генератора. Ему не обязательно соответствует минимальная потеря на текущей выборке. Уверенность округлена до восьми знаков, J до десяти. Для точных значений используют NPZ.
- [Диагностика](diagnostic.json) по времени, классу причины и проверке. Счётчики диагнозов, совпадающих с прошлой причиной, верных диагнозов, исправлений по адресу и отказов идут в порядке Full, Stale и NoHistory. На первом шаге previous_type не определено. Изменения действий, преимущества и потери J относятся к сравнению Full с NoHistory. Для пустых групп указывается только нулевое число наблюдений. Это описательные разрезы, без дополнительного статистического зачёта.

[Программа расчёта](time20.py) · [Диагностика](diagnostic20.py) · [Тесты](tests.log) · [Аудит](audit.log) · [Повтор](replay.log) · [Проверка памяти](memory.log) · [Опись](SHA256SUMS)
