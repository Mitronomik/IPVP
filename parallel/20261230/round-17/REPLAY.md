# Как воспроизвести этап 17

[Общий вывод](README.md) · [План](DESIGN.md) · [Зафиксированные программы](sources.json) · [Коммиты четырёх исследований и дополнения](studies.json) · [Манифест](SHA256SUMS).

Проверено на macOS arm64, Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, без оптимизации Python и с одним потоком BLAS. При другой реализации линейной алгебры возможны различия округления. Для режима чтения Git нужна локальная копия IPVP и история всех четырёх веток. При необходимости выполните `git fetch origin ipvp-d-life-20261229 ipvp-d-routing-20261229 ipvp-d-temporal-20261229 ipvp-b-depth-20261229`.

## Проверить архивы и таблицы

В корне main запустите команды ниже. [Программа](verify.py) читает закреплённые версии через git show и git ls-tree, проверяет имена файлов и SHA-256, неизменность протоколов, программ и первичных результатов вплоть до отчёта. Отдельно проверяет архив H17-P, пересчитывает сводки и статистику, восстанавливает таблицу с 1 280 решениями полной модели и 128 строками H17-P. Для исполнения результатов нужен только Python и указанные библиотеки. Режим с четырьмя папками использует выгруженные копии без проверки истории.

```sh
set -e
hub=parallel/20261230/round-17
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -v)
```

## Восстановить состояния и провести новый запуск с теми же семенами

Продолжение предыдущего блока. Команды создают копии и оставляют первый запуск в сохранности.

```sh
tmp=$(mktemp -d)
echo "$tmp"
git archive ae8b42e089c5888a982ea41ac5952cc432d2f04f imports/life-02/20261229 imports/life-h17/20261230 | tar -x -C "$tmp"
life="$tmp/imports/life-h17/20261230"
git archive 55010308d22743db0adb18bc65a6e2177b6862e8 development/D-routing-17-20261230 | tar -x -C "$tmp"
route="$tmp/development/D-routing-17-20261230"
git archive b0f8d1ed212cc1d488a77d7a79d7a4153cc13255 development/D-temporal-17-20261230 | tar -x -C "$tmp"
time="$tmp/development/D-temporal-17-20261230"
git archive 82b5d438eca51e0c521a15188ce72bd143b9b83e cycles/B-depth-17-20261230 | tar -x -C "$tmp"
depth="$tmp/cycles/B-depth-17-20261230"
d0="$tmp/imports/life-02/20261229/D-open/development/D-20261228-01/d0.py"
python3 -B "$hub/verify.py" "$life" "$route" "$time" "$depth"
for src in "$life" "$route" "$time" "$depth"
do
    (cd "$src" && python3 -B -m unittest -v)
done
python3 -B "$life/check_states.py" "$life/results"
python3 -B "$depth/replay_states.py" "$life/results" "$d0"
python3 -B "$hub/launch.py" "$life" "$route" "$time" "$depth" --output "$tmp/repeat"
python3 -B "$hub/compare_replay.py" "$life" "$route" "$time" "$depth" "$tmp/repeat"
python3 -B "$life/probe_cost/measure.py" "$tmp/cost"
python3 -B "$life/probe_cost/audit.py" "$tmp/cost"
PYTHONPATH="$hub" python3 -B - "$life/probe_cost/results" "$tmp/cost" <<'PY'
from pathlib import Path
import sys
from compare_replay import compare
print(compare(Path(sys.argv[1]),Path(sys.argv[2])), 'arrays verified, JSON identical')
PY
```

[Первая серия](run.json) · [Повтор](replay-run.json) · [Сравнение](replay.log) · [Дополнительное сравнение](https://github.com/Mitronomik/IPVP/blob/ae8b42e089c5888a982ea41ac5952cc432d2f04f/imports/life-h17/20261230/probe_cost/replay.log) · [Общий журнал проверок](checks.log).

Общий симулятор сначала формирует обучение, первую проверку и подтверждение, затем три процесса одновременно проводят анализ на первой проверке. После интерпретации предварительно зарегистрирован и отдельно выполнен H17-P. Повтор первого запуска и дополнительного опыта сохранён в виде журналов точного совпадения. Первичные результаты содержат все повторённые численные данные. Сравнение проверяет типы, формы и значения массивов, а также точное совпадение остальных файлов в results. D-routing-17 хранит CSV и JSON, поэтому его вклад в счётчик массивов равен нулю.

Тест чтения Git с локальными промежуточными деревьями воспроизводит порядок публикаций. Удалённые версии и размеры отдельно проверены по GitHub. Число проверенных файлов общей папки в журнале соответствует состоянию до окончательной записи пояснений и самого журнала. Корневой tools/verify.py применялся к изолированным комплектам текущего этапа.

## Отдельные инструкции

- [Life-H17](https://github.com/Mitronomik/IPVP/blob/ae8b42e089c5888a982ea41ac5952cc432d2f04f/imports/life-h17/20261230/REPLAY.md) · [Первичный архив](https://github.com/Mitronomik/IPVP/tree/7d96f8ee8f2daee110bd178efd7fbe4b5a3ba159/imports/life-h17/20261230/results)
- [D-routing-17](https://github.com/Mitronomik/IPVP/blob/55010308d22743db0adb18bc65a6e2177b6862e8/development/D-routing-17-20261230/REPLAY.md) · [Первичный архив](https://github.com/Mitronomik/IPVP/tree/56e88772ea0d49899638f63a942edda004786481/development/D-routing-17-20261230/results)
- [D-temporal-17](https://github.com/Mitronomik/IPVP/blob/b0f8d1ed212cc1d488a77d7a79d7a4153cc13255/development/D-temporal-17-20261230/REPLAY.md) · [Первичный архив](https://github.com/Mitronomik/IPVP/tree/39c97f37055abdd3a17b17e9299b305872b8ed93/development/D-temporal-17-20261230/results)
- [B-depth-17](https://github.com/Mitronomik/IPVP/blob/82b5d438eca51e0c521a15188ce72bd143b9b83e/cycles/B-depth-17-20261230/REPLAY.md) · [Первичный архив](https://github.com/Mitronomik/IPVP/tree/3957b666e7a9910c6f26f34b620411e817261995/cycles/B-depth-17-20261230/results)
- [Life-H17-P](https://github.com/Mitronomik/IPVP/blob/ae8b42e089c5888a982ea41ac5952cc432d2f04f/imports/life-h17/20261230/probe_cost/README.md) · [Первичный архив](https://github.com/Mitronomik/IPVP/tree/907deb05457cb90f588617c3abdb41c072ec3716/imports/life-h17/20261230/probe_cost/results)
