# Воспроизведение D-routing-20

[Вывод](README.md) · [Протокол](PROTOCOL.md) · [Общий запуск H20](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-20)

Начать из корня IPVP в ветке ipvp-d-routing-20261229. Потребуются локальные объекты Git веток main и ipvp-d-life-20261229. Пересчёт по сохранённым данным использует Python, NumPy и SciPy. Не отключать assert. Окружение при запуске — Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3.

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
for k in test confirm test-raw confirm-raw
do
    git show "$src/$k.npz" > "$tmp/$k.npz"
done
cd development/D-routing-20-20261230
python3 -B -m unittest -v
python3 -B route20.py "$tmp" "$tmp/repeat"
python3 -B audit20.py "$tmp" results
python3 -B audit20.py "$tmp" "$tmp/repeat"
python3 -B replay20.py "$tmp"
python3 -B export20.py "$tmp/repeat" | cmp - cases.csv
python3 -B prices20.py "$tmp" | cmp - prices.csv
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

[route20.py](route20.py) запускает расчёт заранее заданных итогов и отказывается перезаписывать каталог. [audit20.py](audit20.py) не импортирует исходную программу. Он восстанавливает маршруты и исправления, сравнивает значения J, перебирает все 24 перестановки на историю и независимо восстанавливает поправки Холма. [replay20.py](replay20.py) отдельно считывает параметры D0 из сохранённого вектора, рассчитывает активации, физические последствия трёх вмешательств и MSE девяти кодов исправления для 32 движений в каждой ситуации. На ширине три недоступные коды 4–6 имеют стоимость ошибки отказа и исключены из решения. Начальное скрытое состояние обнулено для каждого движения, поэтому рекуррентное слагаемое отсутствует.

[results/summary.json](results/summary.json) хранит статистику в исходных единицах. [results/paired.npz](results/paired.npz) содержит отдельные ключи с префиксами test_ и confirm_. Порядок индексов в массиве gain — линия, история, момент, разность. Последняя ось массива paired совпадает с contrasts из JSON. Поля parts показывают выигрыш за счёт изменения MSE, платы за ремонт и диагностики, все со знаком в пользу full. Стоимость самой диагностики даёт отрицательное слагаемое. В [cases.csv](cases.csv) каждая строка — одно из 3 072 происшествий с ценами и последствиями. Истории и моменты нумеруются с нуля. Коды маршрута q0…q3 описаны в протоколе. Ремонт 0 — отказ от изменения, 1…6 — адрес нейрона с единицы, 7 — исправление привода, 8 — поправка на внешний сдвиг.

[prices20.py](prices20.py) отдельно повторяет выбор при множителях исходной цены. Расчёт [prices.csv](prices.csv) использует неизменные проверки и последствия ремонта. Меняется только явное слагаемое цены в прогнозе и в оценке. J_keep_routes — удержание первоначальных маршрутов с оплатой нового тарифа. best_fixed при каждой цене взят после сравнения с четырьмя постоянными способами и служит описательным ориентиром.

Первоначальный [вариант расчёта](https://github.com/Mitronomik/IPVP/commit/60ee698cdcdd6470c8109ed166bccaa0a2299efe) имел дефект в описательном подсчёте числа различных линий в группах. На синтетических данных до основного запуска выявили, что сворачивалась только ось истории. Для groups.*.lines теперь обе оси событий объединены перед подсчётом. Формулы сравнения, критерии, тарифы, основные счётчики и процедура испытания сохранены.
