# Повтор Life-H17 и H17-P

[Результаты](README.md) · [Все ветки и закреплённые версии](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-17/REPLAY.md) · [Манифест](SHA256SUMS).

Из корня ветки ipvp-d-life-20261229. Требуется соседний каталог imports/life-02/20261229 с прежней версией D0. Проверено на Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, macOS arm64, без оптимизации Python.

```sh
set -e
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd imports/life-h17/20261230
python3 -B -m unittest -v
python3 -B audit17.py results
python3 -B check_states.py results
python3 -B probe_cost/audit.py probe_cost/results
tmp=$(mktemp -d)
python3 -B life17.py "$tmp/life" --workers 3
python3 -B audit17.py "$tmp/life"
python3 -B probe_cost/measure.py "$tmp/cost"
python3 -B probe_cost/audit.py "$tmp/cost"
python3 -B export.py results > "$tmp/cases.csv"
cmp cases.csv "$tmp/cases.csv"
python3 -B export.py probe_cost/results > "$tmp/cost.csv"
cmp probe_cost/cases.csv "$tmp/cost.csv"
```

H17-P использует первоначальные модели и архивы H17 для проверки 512 переходов. Только после этого строится новая панель. Для полного сравнения повторов используйте [общую программу](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-17/compare_replay.py). Время выполнения не входит в метрики.

## Состав архивов

NPZ читаются с allow_pickle=False. Первая ось — линия. В train 512 линий, test и confirm по 128. Режимы в порядке full, reset, blank, shuffle, frozen, lag, direct, fixed, allT. Номера развилок от 0 до 4.

- В [train.npz](results/train.npz) только наблюдения, записанные измерения испытаний, признаки и результаты исполненных действий. Поле events соответствует log без двух экзаменационных MSE. В train-weights лежат начальные и пять последующих состояний. [models.npz](results/models.npz) содержит матрицы случайных признаков и линейные выходы двух сетей.
- В [test.npz](results/test.npz) и [confirm.npz](results/confirm.npz) находятся seeds (серия и номер), law и gap по времени, log по режимам и развилкам, scores и prior с оценками F, G, T после и до поправки соответственно. В log записаны ширина до и после, маршрут, окончательное действие, запись, индекс ключа, индекс прочитанного значения, полученная и использованная награды, текущая и старая MSE, общий расход, рабочие шаги, цена T, цена паузы и цена памяти. Индекс −1 означает отсутствие чтения. Последние три расхода уже включены в общий.
- Отдельная панель first имеет оси линия, режим (без T, сброс, наследование), действие F/G, поколение 0…3 и четыре поля (две MSE, общие MAC, шаги). Отсутствие пробы на этой панели не отменяет единый резерв памяти.
- В файлах с окончанием -signals сохранены признаки, результат для записи, оценки записи и измерения проб. В -weights хранятся начальные веса, все пять состояний полной модели и SHA-256 векторов после каждого решения во всех режимах. Параметры A, B, C, b, c упакованы по строкам с нулевым дополнением до 230 float64. Для всех режимов исходные состояния точно восстанавливает [независимое исполнение действий](check_states.py) с общей D0.
- В [H17-P](probe_cost/results/records.npz) ledger добавляет четвёртый режим продлённой пробы. signals даёт пары текущей и старой ошибок F после двух шагов, G после двух и F после добавочных. actions — ранний и поздний выбор. В [численном аудите](probe_cost/audit.py) отдельно реализованы генератор среды и градиент.
- [Общая таблица](cases.csv) показывает полную модель для двух групп. В [таблице H17-P](probe_cost/cases.csv) указаны раздельные потери продолжений при основных вариантах оплаты.
