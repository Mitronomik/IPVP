# Проверка и повторение этапа 16

[Выводы](README.md) · [Источники и протоколы](sources.json) · [Четыре исходных исследования](studies.json) · [Дополнительная проверка](signal.json) · [Опись](SHA256SUMS)

Проверено на Python 3.12.10 с NumPy 2.1.3, SciPy 1.15.3, macOS arm64, по одному потоку BLAS. Оптимизацию Python не включать. Другая реализация линейной алгебры может изменить последние разряды или близкие решения. Для проверки истории нужны Git-объекты четырёх веток. При необходимости получите их командой `git fetch origin ipvp-d-life-20261229 ipvp-d-routing-20261229 ipvp-d-temporal-20261229 ipvp-b-depth-20261229`.

## Проверить данные без повторного обучения

Команды выполняются из корня IPVP на main. [verify.py](verify.py) собирает отчёты по закреплённым коммитам без переключения веток. Программа проверяет описи SHA-256, неизменность протоколов, программ и первичных результатов, независимо пересчитывает решения, сравнения и итоговые таблицы, восстанавливает 768 и 2 048 строк журналов и диаграмму. Для полного пересчёта состояний и повторного запуска используйте второй блок.

```sh
set -e
hub=parallel/20261230/round-16
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -v)
```

## Выгрузить данные в отдельное дерево и повторить с нуля

Продолжение предыдущего блока. Прежние файлы остаются на месте. Для запуска дополнительного опыта берутся зафиксированные модели H16 из ветки Life. Точность повтора H16 проверяется отдельно перед этим шагом.

```sh
tmp=$(mktemp -d)
echo "$tmp"
git archive 33ac0cf0cb4a1793ab7b346ba7020e46bde375af imports/life-02/20261229 imports/life-h14/20261230 imports/life-h15/20261230 imports/life-h16/20261230 | tar -x -C "$tmp"
life="$tmp/imports/life-h16/20261230"
git archive 07873b646dd6a8f0e4eeab782c3d6d5d6df2e57e development/D-routing-16-20261230 | tar -x -C "$tmp"
route="$tmp/development/D-routing-16-20261230"
git archive dffc29b04247ffbdb40075fb360637971b859d85 development/D-temporal-16-20261230 | tar -x -C "$tmp"
time="$tmp/development/D-temporal-16-20261230"
git archive 5d800493bd6976c85387e636967710531e7ce98a cycles/B-depth-16-20261230 | tar -x -C "$tmp"
depth="$tmp/cycles/B-depth-16-20261230"
git archive 7c6e4d9253779f2cab2ffcafcf4b895805c2f8f2 imports/life-h16-s/20261230 | tar -x -C "$tmp"
signal="$tmp/imports/life-h16-s/20261230"
python3 -B "$hub/verify.py" "$life" "$route" "$time" "$depth" "$signal"
for src in "$life" "$route" "$time" "$depth" "$signal"
do
    (cd "$src" && python3 -B -m unittest -v)
done
(cd "$life" && python3 -B check_states.py results)
python3 -B "$hub/launch.py" "$life" "$route" "$time" "$depth" --output "$tmp/repeat"
python3 -B "$hub/compare_replay.py" "$life" "$route" "$time" "$depth" "$tmp/repeat"
python3 -B "$signal/signal16.py" "$tmp/extra" --workers 3
python3 -B "$signal/inspect_signal.py" "$signal/results" "$tmp/extra"
python3 -B "$signal/audit_signal.py" "$life/results" "$tmp/extra"
```

[Запуск основного опыта](run.json) · [Повтор](replay-run.json) · [Сравнение](replay.log) · [Проверки](checks.log) · [Повтор отдельного опыта](https://github.com/Mitronomik/IPVP/blob/7c6e4d9253779f2cab2ffcafcf4b895805c2f8f2/imports/life-h16-s/20261230/replay.log).

Сначала сформированы общие состояния и продолжения Life, затем одновременно запущены три сопутствующих расчёта. Их статистика связана. В основном повторе 78 + 34 + 94 + 70 = 276 массивов, в дополнительном 18. Сравнение требует точного совпадения значений, размерностей и типов массивов и побайтового совпадения таблиц и JSON в results. Запуски и повторы использовали отдельные каталоги. Для NPZ проверяется содержимое массивов, упакованные файлы основного запуска дополнительно защищены описью.

Для проверки режима Git локально построены временные деревья с отдельными версиями протоколов, программ, результатов и отчётов. Опубликованные идентификаторы и размеры файлов сверены с GitHub отдельно. Число файлов общей папки в [журнале](checks.log) относится к моменту проверки до окончательной записи журнала и пояснений.

## Данные и подробные инструкции

- [Life-H16](https://github.com/Mitronomik/IPVP/blob/33ac0cf0cb4a1793ab7b346ba7020e46bde375af/imports/life-h16/20261230/REPLAY.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/c28e3582e8f7dc09c051a3870abdfe796639c63f/imports/life-h16/20261230/results)
- [D-routing-16](https://github.com/Mitronomik/IPVP/blob/07873b646dd6a8f0e4eeab782c3d6d5d6df2e57e/development/D-routing-16-20261230/REPLAY.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/4e691acbe126877ab6eb6bfe237658079551a83a/development/D-routing-16-20261230/results)
- [D-temporal-16](https://github.com/Mitronomik/IPVP/blob/dffc29b04247ffbdb40075fb360637971b859d85/development/D-temporal-16-20261230/REPLAY.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/c2dfae692782a3742a9f74b4d74b3a6a2e79695c/development/D-temporal-16-20261230/results)
- [B-depth-16](https://github.com/Mitronomik/IPVP/blob/5d800493bd6976c85387e636967710531e7ce98a/cycles/B-depth-16-20261230/REPLAY.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/20629d22d64ce35b144c2fed93ce22085d14a230/cycles/B-depth-16-20261230/results)
- [Life-H16-S](https://github.com/Mitronomik/IPVP/blob/7c6e4d9253779f2cab2ffcafcf4b895805c2f8f2/imports/life-h16-s/20261230/README.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/30a691e6947fc09c01ee02e7ff12a2fbeaca04b9/imports/life-h16-s/20261230/results)
