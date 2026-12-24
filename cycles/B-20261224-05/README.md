# B-20261224-05 · Поиск после неудач

[Научный отчёт](decision.md) · [Решения по основным критериям](results/decision.json) · [Отдельный результат длительного отключения](results/recovery.json)

24 декабря 2026 года. Архив включает все 12 групп из трёх GRU и продолжения всех 12 основных сетей. Предыдущие серии сохранены. Для выполнения программ нужны также модули из первого и второго циклов, перечисленные в [контрольных суммах исходного кода](audit/frozen.sha256).

## Порядок работы

| Этап | Зафиксированный материал |
|---|---|
| До первичного опыта | [Протокол](protocol.md) · [c7e4ee0](https://github.com/Mitronomik/IPVP/commit/c7e4ee018d382c668afeb2afdc18b5116beedf0b) |
| До обучения | [Код](src/learn.py), [математический ориентир](audit/oracle.txt), [проверки](audit/preflight.txt) · [ff4d11f](https://github.com/Mitronomik/IPVP/commit/ff4d11f47f87c0d95f74ce00cf4cfe46fb972467) |
| Первичный опыт | [Исходные архивы](artifacts/), [сводка запусков](results/runs.csv), [проверка весов](audit/replay.log), [независимый пересчёт](audit/independent.log) · [0701806](https://github.com/Mitronomik/IPVP/commit/0701806a0903416fbfa3ef5bf73fb520c8abdda2) |
| До дополнительного расчёта | [План отключения и восстановления](secondary/protocol.md), [продолжение обучения](secondary/restore.py) · [b8a46ec](https://github.com/Mitronomik/IPVP/commit/b8a46eca704cc37f86d16c0b883fcebaa0c1aad8) |
| Дополнительный опыт | [Исходные архивы](secondary/artifacts/), [проверка обеих ветвей](audit/recovery-replay.log) · [e311264](https://github.com/Mitronomik/IPVP/commit/e311264c7f69afe15e252b54ea97d9d609dcda64) |

## Как читать данные

- Каждый файл search_*.zip хранит metadata.json, журнал среды receipt, журналы видимых событий active_log и independent_log, а также веса трёх сетей на пяти шагах. Наблюдатель получает active_log. В [learn.py](src/learn.py) функции decode_world и unpack раскрывают массивы uint32. Для чтения NPY достаточно NumPy с allow_pickle=False.
- [Обучение](results/learning.csv) и [вероятность хотя бы одной пробы](results/acquisition.csv) разделяют выбор самого вероятного действия и случайную выборку во время обучения. [Все сценарии](results/scenarios.csv), [средние](results/averages.csv), [сравнения](results/contrasts.csv) и [простые правила](results/rules.csv) вычисляет [evaluate.py](src/evaluate.py).
- В строках low цена 0,04, ответ в начале отсутствует. В path точка обозначает пропуск, L и R обозначают приборы. Для основных условий это путь пустых ответов. Для free начальный ответ уже известен. Поле persisted означает четыре и более пробы, p_fourth учитывает ранние ответы. Пустая условная доля означает отсутствие подходящих эпизодов.
- При сравнении разных ролей accuracy и utility оцениваются на общей задаче с информативным прибором, если не указано особое условие. Поле decoupled даёт чистый выигрыш при независимости показания от цели и тех же расходах. У контрольных сетей при низкой цене расходы нулевые. Поле free_rate измеряет долю использованных ходов в каждом сценарии, для критерия V взята строка free.
- В каждом recovery_*.zip сохранены обе ветви, включая общую фазу отключения и состояния оптимизатора на старте продолжения. [События обучения](results/recovery-events.csv) учитывают реально выполненные действия. [Срезы по сетям](results/recovery-scores.csv), [средние срезы](results/recovery-averages.csv) и [парная таблица](results/recovery.csv) оценивают поведение при фиксированных весах. Отбор четырёх случаев задан полем eligible. Условия и критерии приведены в [протоколе](secondary/protocol.md).
- [График](results/recovery.svg) построен из парной таблицы. В нём номер строки равен index + 1. В таблице и на графике нет отбора по лучшему промежуточному результату.

## Воспроизведение

Исходная [среда](audit/environment.txt) включает Python 3.12.16, NumPy 2.3.5 и SciPy 1.17.0 на Linux x86_64. Отличия в вычислениях BLAS могут повлиять на побитовое воспроизведение. Из корня полной копии репозитория в Bash выполнить проверку опубликованного архива.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 tools/verify.py
cd cycles/B-20261224-05
sha256sum -c audit/frozen.sha256
python3 tests/oracle.py
PYTHONPATH=src python3 tests/preflight.py
python3 tests/independent.py
seq 0 11 | xargs -P 4 -n1 env PYTHONPATH=src python3 tests/replay.py
seq 0 11 | xargs -P 4 -n1 python3 tests/recovery.py
```

Пересчёт производных таблиц и рисунка без изменения архива, из каталога этого цикла в той же оболочке.

```bash
cycle="$PWD"
scratch="$(mktemp -d)"
ln -s "$cycle/artifacts" "$scratch/artifacts"
mkdir "$scratch/results"
(
  cd "$scratch"
  python3 "$cycle/src/evaluate.py"
  python3 "$cycle/secondary/score.py"
  python3 "$cycle/src/figure.py"
  python3 "$cycle/tests/independent.py"
)
diff -qr results "$scratch/results"
```

Для нового обучения использовать отдельную полную копию проекта. Начать в каталоге цикла при тех же настройках потоков. Команды сохраняют исходные данные этой копии в соседних каталогах. Время выполнения входит в метаданные и будет отличаться при повторе.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mv artifacts original
mv secondary/artifacts secondary/original
mv results old-results
mkdir artifacts secondary/artifacts results
seq 0 11 | xargs -P 4 -n1 sh -c 'timeout 1800 python3 src/learn.py "$1" artifacts' job
seq 0 11 | xargs -P 4 -n1 timeout 1800 python3 secondary/restore.py
python3 src/evaluate.py
python3 secondary/score.py
python3 src/figure.py
python3 tests/independent.py
seq 0 11 | xargs -P 4 -n1 env PYTHONPATH=src python3 tests/replay.py
seq 0 11 | xargs -P 4 -n1 python3 tests/recovery.py
```

Проверка из журналов воспроизвела все сохранённые основные веса. Вторая реализация GRU пересчитала 396 сочетаний сети и теста с наибольшим расхождением 1,87 × 10⁻¹⁴. Сопоставлены обе ветви всех 12 продолжений до первого показания. Наибольшее расхождение при проверке итоговых оценок продолжения меньше 9 × 10⁻¹⁶.
