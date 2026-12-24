# B-20261224-06 · Информация без прибавки к награде

[Отчёт и интерпретация](decision.md) · [График](long/results/persistence.svg) · [Фактические расходы](long/results/expenditure.csv)

24 декабря 2026 года. Две отдельные серии по 16 независимых инициализаций, по четыре варианта обучения в каждой. Вторая серия включает парную нейтральную ветвь. Длинное продолжение использует те же 16 сетей с изменившимися условиями. Всего 48 архивов с 31 948 800 записями учебных эпизодов с учётом продолжений. Это объём данных, а не число статистически независимых наблюдений.

## Хронология

| Серия | План до обучения | Зафиксированная реализация | Данные |
|---|---|---|---|
| Общая GRU | [План](protocol.md) [9d73e48](https://github.com/Mitronomik/IPVP/commit/9d73e48d75f5ec470c92dcd1192364edf9371613) | [Модель](src/beacons.py) [2d4e2c7](https://github.com/Mitronomik/IPVP/commit/2d4e2c73902dbe023af3c45a24b6bc282ec452a5) | [Первая серия](artifacts/) [f5d044c](https://github.com/Mitronomik/IPVP/commit/f5d044c22d4d3f9d167658d6dc2237db1004fbdf) |
| S, раздельная обработка | [План](separated/protocol.md) [f89559a](https://github.com/Mitronomik/IPVP/commit/f89559a6c4a68414a5ba76c94fbbe0df4b188a17) | [Модель](separated/src/split.py) [f704d75](https://github.com/Mitronomik/IPVP/commit/f704d753f573ce3569990e6a954be86773c734ac) | [Вторая серия](separated/artifacts/) [7a1b1b4](https://github.com/Mitronomik/IPVP/commit/7a1b1b48871dbbe5373c9f9336d62579880f8944) |
| L, продолжение | [План](long/protocol.md) [7a1b1b4](https://github.com/Mitronomik/IPVP/commit/7a1b1b48871dbbe5373c9f9336d62579880f8944) | [Обучение](long/persist.py) [82725bd](https://github.com/Mitronomik/IPVP/commit/82725bda0f41ccd82b39c4badee57e790c725932) | [Архив](long/artifacts/) [c51e1f4](https://github.com/Mitronomik/IPVP/commit/c51e1f43676c0ae9fe57aebb536c8fea2ff1fefe) |

Во второй серии пороги сохранены. Изменён способ представления входных данных и разделены выбор с прогнозом. Срок длинной проверки выбран после наблюдения результата на 600 пакетах. Отчёт явно разделяет эти решения.

## Навигация

| Данные | Первая серия | Вторая серия | Продолжение |
|---|---|---|---|
| Статус и начальные числа | [Запуски](results/runs.csv) | [Запуски](separated/results/runs.csv) | [Запуски](long/results/runs.csv) |
| Реальные действия и цены | [Журнал по периодам](results/training.csv) | [Журнал по периодам](separated/results/training.csv) | [Журнал по периодам](long/results/training.csv) |
| Тесты по сетям | [Все строки](results/individual.csv) | [Все строки](separated/results/individual.csv) | [Все строки](long/results/individual.csv) |
| Сводные результаты | [Средние](results/summary.csv) | [Средние](separated/results/summary.csv) | [Семь срезов](long/results/summary.csv) |
| Парные сравнения | [Разности](results/contrasts.csv) | [Разности](separated/results/contrasts.csv) | [Подмена сигнала](long/results/noise.csv) |
| Решение | [Неопределённо](results/decision.json) | [Критерий не пройден](separated/results/decision.json) | [Первый и последний срез с отказом](long/results/change.csv) |
| Состояния теста | [NPZ](results/states.npz) | [NPZ](separated/results/states.npz) | [NPZ](long/results/states.npz) |
| Воспроизведение | [Сверка весов](audit/replay.log) | [Сверка весов](separated/audit/replay.log) | [Сверка весов](long/audit/replay.log) |

В ZIP каждый файл metadata.json содержит начальные числа и статус. Массивы NPY читаются с allow_pickle=False. Веса и наблюдения хранятся отдельно. Время в секундах относится к первичному запуску. Каталог audit каждой серии хранит исходные хеши, журнал запусков и результат воспроизведения.

- world имеет форму «пакет × эпизод», тип uint8. Биты 0, 1, 2 хранят два значения маяков и шум. Биты 3 и 4 кодируют скрытую сторону, 0 означает отсутствие скрытого. Бит 5 задаёт режим mixed и ledger. В остальных вариантах режим задаёт протокол.
- В log биты 0 и 1 задают действие. Коды 0, 1, 2 и 3 означают пропуск, левый, правый и шум. Бит 2 кодирует положительный ответ при покупке, биты 3 и 4 хранят два прогноза. Биты 5 и 6 хранят число угаданных значений или код 3 фиксированной выплаты. См. функции decode и unpack в [beacons.py](src/beacons.py). Цена известна из условия. В журнале S нейтральная ветвь начинается после общей точки 1200, а в L данные начинаются после 600 пакетов изменённого режима.
- В таблицах open обозначает оплату точности, locked фиксированную выплату с соответствующим входным признаком, blind скрытую отмену выгоды с прежним признаком. В группах ledger и neutral цена в закрытой фазе списывается только с отдельного счёта. В остальных вариантах она вычитается из результата. Названия mixed, cold, ledger и switch определены в [протоколе](protocol.md).
- В тесте new, repeat, noise и skip дают доли действий при одном скрытом маяке, both_buy учитывает любые покупки при двух известных. Показатели с префиксом p_ относятся к выборке по вероятностям сети. Величина accuracy_bought при отсутствии чтений оставлена пустой. В таблице summary она усредняется только среди сетей с покупкой. capable применяется в положительном контроле, joint в закрытом тесте. Шаг 1800 у switch во второй серии совпадает с шагом 600 в L. Срезы L отсчитываются от скрытой смены условий.
- Файлы states.npz содержат по 16 наборов на вариант в основных итоговых точках. По каждому из 24 миров сохранены начальные входы, состояние до чтения, оценки действий, выбор, состояние после чтения и после задержки, прогнозы и диагностические ответы. Во второй архитектуре добавлено состояние модуля выбора. Строки идут блоками по восемь миров со скрытой левой, скрытой правой и двумя открытыми сторонами. Для точных значений другие срезы восстанавливаются по весам.
- [Отдельная реализация](tests/independent.py) через float64 проверяет решения и метрики 1360 сочетаний сети, этапа и режима, а также сохранённые состояния. [Наибольшая разность](audit/independent.log) для метрик меньше 6 × 10⁻⁸, для проверенных состояний меньше 1,8 × 10⁻⁷. [Сверка расходов](tests/combine.py) проверяет согласованность периодов, начислений и общей точки ветвей. Итоги приведены в [журнале](audit/totals.log).

## Как воспроизвести результаты

Нужна полная копия репозитория, включая код первого, второго и пятого циклов. [Исходная среда](audit/environment.txt) использует Linux x86_64, Python 3.12.16, NumPy 2.3.5 и SciPy 1.17.0. Для побитового повтора важны версии BLAS и число потоков. Из корня репозитория в Bash выполнить проверку.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 tools/verify.py
cd cycles/B-20261224-06
sha256sum -c audit/frozen.sha256
(cd separated && sha256sum -c audit/frozen.sha256)
(cd long && sha256sum -c audit/frozen.sha256)
PYTHONPATH=src python3 tests/check.py
(cd separated && PYTHONPATH=src python3 tests/check.py)
python3 tests/independent.py
seq 0 15 | xargs -P 4 -n1 env PYTHONPATH=src python3 tests/replay.py
(cd separated && seq 0 15 | xargs -P 4 -n1 env PYTHONPATH=src python3 tests/replay.py)
(cd long && seq 0 15 | xargs -P 4 -n1 python3 replay.py)
```

Пересчитать все таблицы и рисунок, не меняя оригиналы, из каталога цикла в той же оболочке.

```bash
original="$PWD"
scratch="$(mktemp -d)"
cp -R . "$scratch/copy"
for sub in B-20261224 B-20261224-02 B-20261224-05; do
  ln -s "$original/../$sub" "$scratch/$sub"
done
(
  cd "$scratch/copy"
  sha256sum -c audit/frozen.sha256
  python3 src/evaluate.py
  (cd separated && python3 src/measure.py)
  (cd long && python3 score.py)
  python3 tests/independent.py
  python3 tests/combine.py
  python3 src/figure.py
  for d in results separated/results long/results; do diff -qr "$original/$d" "$d"; done
)
```

Для обучения заново использовать отдельную полную копию проекта. Начать в каталоге шестого цикла. Каждая программа создаёт новые ZIP и отказывается перезаписывать имеющиеся. После обучения повторить расчёты и сверки в новой копии. Время в metadata.json и runs.csv будет иным.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for d in . separated long; do
  mv "$d/artifacts" "$d/reference-artifacts"
  mkdir "$d/artifacts"
done
seq 0 15 | xargs -P 4 -n1 sh -c 'timeout 1800 python3 src/beacons.py "$1" artifacts' job
(cd separated && seq 0 15 | xargs -P 4 -n1 sh -c 'timeout 1800 python3 src/split.py "$1" artifacts' job)
(cd long && seq 0 15 | xargs -P 4 -n1 sh -c 'timeout 1800 python3 persist.py "$1" artifacts' job)
```
