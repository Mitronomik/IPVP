# Воспроизведение этапа 14

[Общий вывод](README.md) · [Опись общей папки](SHA256SUMS) · [Точные версии протоколов, программ, данных и отчётов](studies.json)

Выполнять из корня полной копии IPVP с общей папкой на main. Использованы macOS arm64, Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3 и PyTorch 2.6.0 CPU. Нужен запуск с включёнными проверками Python. При другом порядке операций линейной алгебры возможны различия округления. Для повторения используйте окружение без переменных IPVP_* для переопределения путей.

## Проверка готовых результатов

```sh
set -e
hub=parallel/20261230/round-14
export KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -v test_recheck.py)
```

[Проверка](verify.py) читает файлы через git show по зафиксированным коммитам. Она сверяет описи каждого опыта и неизменность протоколов, исполняемых файлов, журналов и массивов между коммитами. При отсутствии объектов в обычном клоне с origin можно получить ветки через `git fetch origin ipvp-d-routing-20261229 ipvp-d-temporal-20261229 ipvp-b-depth-20261229 ipvp-d-life-20261229`. Для поверхностного клона понадобится также история до исходных фиксаций.

- [recheck.py](recheck.py) без импорта симуляторов заново считает эффекты, поправки, покрытие и вердикты из массивов. Веткам соответствует порядок D-routing, D-temporal, B-depth, Life.
- [compare_scores.py](compare_scores.py) сверяет расчёт с отчётами четырёх веток. [paired_check.py](paired_check.py) отдельно пересчитывает диагностику Life из парных продолжений. Допуск для числового сравнения основной сводки 10⁻¹⁰.
- [plot.py](plot.py) восстанавливает [рисунок](effects.svg). Для него проверяется полное совпадение исходного SVG.

## Отдельная копия и новый параллельный запуск

Продолжение предыдущего блока. Команды извлекают указанные версии в новый каталог. Архив ветки поиска содержит общие зависимости D. Для остальных опытов берём программы, веса и описи предшественников.

```sh
base=$(mktemp -d)
echo "$base"
git archive e7b9f28fd094bc499fa63d6a7657c898f82859fd development tools/verify.py | tar -x -C "$base"
git archive 08c0a542a3a5590bd0880f0d623139e71eba041e development/D-temporal-04-20261229 development/D-temporal-06-20261229 development/D-temporal-07-20261229 development/D-temporal-08-20261229 development/D-temporal-09-20261229 development/D-temporal-10-20261229 development/D-temporal-11-20261229 development/D-temporal-12-20261229 development/D-temporal-13-20261230 development/D-temporal-14-20261230 | tar -x -C "$base"
git archive ae66fbc64a0f3cd2968a2c1a137eee2a17c29c1d cycles/B-depth-01-20261229 cycles/B-depth-04-20261229 cycles/B-depth-05-20261229 cycles/B-depth-06-20261229 cycles/B-depth-07-20261229 cycles/B-depth-08-20261229 cycles/B-depth-09-20261229 cycles/B-depth-10-20261229 cycles/B-depth-11-20261229 cycles/B-depth-12-20261229 cycles/B-depth-13-20261230 cycles/B-depth-14-20261230 | tar -x -C "$base"
git archive 554731e4591a82b959f753720038976db2144954 imports/life-02/20261229 imports/life-h14/20261230 | tar -x -C "$base"
r="$base/development/D-routing-14-20261230"
t="$base/development/D-temporal-14-20261230"
d="$base/cycles/B-depth-14-20261230"
l="$base/imports/life-h14/20261230"
python3 -B "$hub/verify.py" "$r" "$t" "$d" "$l"
for src in "$r" "$t" "$d" "$l"
do
    (cd "$src" && python3 -B -m unittest -v)
done
python3 -B "$hub/launch.py" "$r" "$t" "$d" "$l" --output "$base/repeat"
python3 -B "$hub/compare_replay.py" "$r" "$t" "$d" "$l" "$base/repeat"
python3 -B "$hub/recheck.py" "$base/repeat/D-routing-14" "$base/repeat/D-temporal-14" "$base/repeat/B-depth-14" "$base/repeat/Life-H14" > "$base/recomputed.json"
diff -u "$hub/summary.json" "$base/recomputed.json"
python3 -B "$l/paired14.py" "$base/paired"
PYTHONPATH="$hub" python3 -B -c 'from compare_replay import Path,compare,sys; print(compare(*map(Path,sys.argv[1:])))' "$l/paired" "$base/paired"
```

Режим verify.py с четырьмя путями сверяет описи по зафиксированным хешам без чтения исторических коммитов. [Сравнение](compare_replay.py) требует одинаковый состав файлов в results, одинаковые ключи, формы, типы и значения массивов NPZ и побайтовое совпадение остальных файлов результатов. Время работы, журналы процессов и служебные поля упаковки NPZ не входят в сравнение. Дополнительная проверка Life читает закреплённые снимки из первоначальных results, основной повтор сверяется с ними независимо.

[Общий запуск](run.json) · [Изолированный повтор](replay-run.json) · [Сверка](replay.log). В [журнале тестов](checks.log) режим Git испытан на изолированном дереве с локальными ссылками до добавления самого журнала. Конечный состав определяет опись. Удалённые версии и идентификаторы объектов GitHub сверяются отдельно.

## Подробные инструкции

- [D-routing-14](https://github.com/Mitronomik/IPVP/blob/e7b9f28fd094bc499fa63d6a7657c898f82859fd/development/D-routing-14-20261230/REPLAY.md)
- [D-temporal-14](https://github.com/Mitronomik/IPVP/blob/08c0a542a3a5590bd0880f0d623139e71eba041e/development/D-temporal-14-20261230/REPLAY.md)
- [B-depth-14](https://github.com/Mitronomik/IPVP/blob/ae66fbc64a0f3cd2968a2c1a137eee2a17c29c1d/cycles/B-depth-14-20261230/REPLAY.md)
- [Life-H14](https://github.com/Mitronomik/IPVP/blob/554731e4591a82b959f753720038976db2144954/imports/life-h14/20261230/REPLAY.md)
