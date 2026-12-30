# Воспроизведение D-temporal-21

[Выводы](README.md) · [Протокол](PROTOCOL.md) · [Результаты](results/summary.json) · [Сводка этапа](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-21)

Скрипты не обучают модели и не изменяют первичные данные. Проверено на Python 3.12.10 с NumPy 2.1.3 и SciPy 1.15.3. Используйте обычный режим Python с включёнными проверками assert. Выполните в корне полного клона IPVP в ветке ipvp-d-temporal-20261229. Потребуются объекты main, ipvp-d-life-20261229 и ipvp-d-choice-data-20261230.

```sh
set -e
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
echo "$tmp"
git show origin/main:parallel/20261230/round-21/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H21']
print(life['results']+':'+life['folder']+'/results')
PY
)
for k in test confirm test-physical confirm-physical
do
    git show "$src/$k.npz" > "$tmp/$k.npz"
done
git show 057ba537996403df388aae0e173026518d95babb:imports/life-h20/20261230/results/models.npz > "$tmp/h20.npz"
cd development/D-temporal-21-20261230
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v
python3 -B audit21.py "$tmp" results
python3 -B replay_memory21.py "$tmp" "$tmp/h20.npz"
python3 -B time21.py "$tmp" "$tmp/repeat"
python3 -B audit21.py "$tmp" "$tmp/repeat"
mkdir "$tmp/check"
python3 -B export21.py "$tmp/repeat" "$tmp/check"
cmp windows.csv "$tmp/check/windows.csv"
cmp diagnostic.json "$tmp/check/diagnostic.json"
cmp results/summary.json "$tmp/repeat/summary.json"
python3 -B - "$tmp" <<'PY'
import gzip,sys,numpy as np
from pathlib import Path
root = Path(sys.argv[1])
count = 0
for name in ('test.npz','confirm.npz'):
    with np.load(Path('results')/name,allow_pickle=False) as a, np.load(root/'repeat'/name,allow_pickle=False) as b:
        assert sorted(a.files)==sorted(b.files)
        for k in a.files:
            np.testing.assert_array_equal(a[k],b[k],strict=True)
            count += 1
with gzip.open('events.csv.gz') as a, gzip.open(root/'check/events.csv.gz') as b:
    assert a.read()==b.read()
print(count,'arrays and event ledger matched')
PY
```

## Независимые проверки

[Аудит](audit21.py) проходит все решения по порядку. Он восстанавливает применённую коррекцию из предложения и состояния предыдущего такта, учитывает цену перемены, пересчитывает две одношаговые замены и границы интервалов. Классификация возвратов строится по списку завершённых отрезков. Пересчитываются оба семейства критериев, охват и описательные профили.

[Воспроизведение источника](replay_memory21.py) принимает вторым аргументом файл models.npz H20 или путь к каталогу development/D-choice-data-20261230 в срезе 057ba537. Проверяется SHA-256 весов. По отложенному ответу, сигналу и уровням шума программа заново получает запись H20 без прежней истории. По случайному потоку и записи предыдущего такта восстанавливает честные и искажённые указатели. По каждому из трёх датчиков пересчитывает прогноз, решение об отказе и адрес внутренней коррекции. Скрытая причина известна только оценщику при сверке расписания. Входом служат измеренные отклики из Life-H21. Их физическая генерация проверяется отдельно в общей работе.

## Что сохранено

- [Первичные результаты](results/) содержат по одному архиву NPZ на группу и summary.json. На первом месте линия, затем мир W0, W1, W2 и шаг 0…47. Физические причины, записи и тип перехода общие для миров. Порядок режимов по последней оси route, action и J — Full, Always, Never. У alternatives и local последняя ось задаёт замену бесплатного решения на чтение и на удержание. Контрасты в матрице contrast идут в порядке поля contrasts сводки.
- [Журнал событий](events.csv.gz) содержит 36 864 строки, по одной на каждый шаг, мир и линию. Метки restore, distort и stable соответствуют W0, W1 и W2. В поле high указан режим указателя, honest означает буквальное сохранение записи. Коды причины и рекомендации — 0 нейрон, 1 передача команды, 2 внешний мир. Значение −1 указывает на отсутствие записи. Этап change означает смену без возврата. В поле full_route коды 0, 1, 2, 3 и 4 обозначают удержание, применение рекомендации, отключения, обратную и нейтральную команды. Действие 0 сохраняет исходное состояние, 1…6 возвращают усиление нейрону с номером на единицу меньше, 7 и 8 корректируют канал и прогноз мира.
- [Выравнивание по границам](windows.csv) указывает числа событий и средние J по 128 линиям на каждом смещении −6…13 от a или b. Смещение 0 входит в новую фазу. faithful означает совпадение указателя с записью, applicable — совпадение рекомендации с текущей причиной. read обозначает выбор маршрута памяти, read_and_changed — фактическое изменение коррекции через этот маршрут. read_correct учитывает совпадение класса при чтении, без требования верного номера узла.
- [Разбор действий](diagnostic.json) описывает решения в шести шагах основного окна. lines_up и lines_down сравнивают обращение при исправном и нарушенном указателях на той же линии. Счётчики applied_correct и applied_wrong относятся к смене коррекции через чтение и совпадению класса с текущей причиной. Сравнения local_better и local_worse относятся к состояниям, в которых замена бесплатного решения действительно изменила коррекцию. В поле changed_delta содержатся среднее изменение доли обращений, повлёкших смену коррекции, и границы обычного 95% парного интервала по линиям. Эти данные описательные.

[Код эксперимента](time21.py) · [Выгрузка](export21.py) · [Тесты](tests.log) · [Аудит](audit.log) · [Повтор](replay.log) · [Восстановление записей](memory.log) · [Опись](SHA256SUMS)
