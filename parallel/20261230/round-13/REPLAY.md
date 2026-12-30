# Воспроизведение этапа 13

[Общий вывод](README.md) · [Опись общей папки](SHA256SUMS) · [Точные версии протоколов, программ, данных и отчётов](studies.json)

Выполнять из корня полной копии IPVP на ветке main. Проверено на macOS arm64, Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3 и PyTorch 2.6.0 CPU. Нужен запуск Python с включёнными проверками. При другом порядке операций линейной алгебры возможны различия округления. Для повторения используйте окружение без переменных IPVP_* для переопределения путей.

## Проверка готовых результатов

```sh
hub=parallel/20261230/round-13
export KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -v test_recheck.py)
```

[verify.py](verify.py) читает файлы через git show по зафиксированным коммитам. Проверяет описи каждого опыта и неизменность протоколов, исполняемых файлов, журналов и массивов между коммитами. При отсутствии объектов в обычном клоне с origin можно получить ветки через `git fetch origin ipvp-d-routing-20261229 ipvp-d-temporal-20261229 ipvp-b-depth-20261229`. Для поверхностного клона понадобится также история до исходных фиксаций.

- [recheck.py](recheck.py) вычисляет оценки и зачёты из первичных записей без импорта симуляторов, моделей или их статистического кода.
- [compare_scores.py](compare_scores.py) сверяет интервалы, поправки, решения, условия покрытия и защитные проверки с отчётами веток. Различия из-за округления долей проверяются отдельно по каждой из 13 строк для каждого условия. Требуется точное совпадение набора четырёх известных ничьих и модуль невязки не более 2 × 10⁻¹⁶.
- [sensitivity.py](sensitivity.py) воспроизводит дополнительный разбор после просмотра данных. При последовательном исключении одной траектории из поиска три серии сохраняют равный вес. Вклад крупных ошибок рассчитывается на исходном числе окон. Оба расчёта описательные.
- [plot.py](plot.py) восстанавливает [рисунок](effects.svg). Сравнение числами допускает отклонение менее 10⁻¹⁰ для вещественных оценок. Для рисунка проверяется полное совпадение исходного SVG.

Режим с тремя аргументами читает папки в порядке поиск, память, сбор опыта. В этом режиме описи проверяются по зафиксированным хешам, без сравнения ранних версий в Git.

## Новый одновременный запуск

Продолжение предыдущего блока. Команды извлекают ровно указанные версии в новый каталог. Результаты не перезаписываются. Архив ветки поиска содержит общие зависимости D. Для остальных двух опытов нужны перечисленные каталоги с программами, весами и описями предшественников.

```sh
set -e
base=$(mktemp -d)
echo "$base"
git archive d3b43499d413dba5f7b2cfdc27d7d814d7a7cb7a development tools/verify.py | tar -x -C "$base"
git archive 38fc7150afa1729cd3f3e665c625c5e7c91e011a development/D-temporal-04-20261229 development/D-temporal-06-20261229 development/D-temporal-07-20261229 development/D-temporal-08-20261229 development/D-temporal-09-20261229 development/D-temporal-10-20261229 development/D-temporal-11-20261229 development/D-temporal-12-20261229 development/D-temporal-13-20261230 | tar -x -C "$base"
git archive ccd4d613e6ba83cb90305e20408f77f98175d59c cycles/B-depth-01-20261229 cycles/B-depth-04-20261229 cycles/B-depth-05-20261229 cycles/B-depth-06-20261229 cycles/B-depth-07-20261229 cycles/B-depth-08-20261229 cycles/B-depth-09-20261229 cycles/B-depth-10-20261229 cycles/B-depth-11-20261229 cycles/B-depth-12-20261229 cycles/B-depth-13-20261230 | tar -x -C "$base"
r="$base/development/D-routing-13-20261230"
t="$base/development/D-temporal-13-20261230"
d="$base/cycles/B-depth-13-20261230"
python3 -B "$hub/verify.py" "$r" "$t" "$d"
python3 -B "$hub/launch.py" "$r" "$t" "$d" --output "$base/repeat"
python3 -B "$hub/compare_replay.py" "$r" "$t" "$d" "$base/repeat"
python3 -B "$hub/recheck.py" "$base/repeat/D-routing-13" "$base/repeat/D-temporal-13" "$base/repeat/B-depth-13" > "$base/recomputed.json"
diff -u "$hub/summary.json" "$base/recomputed.json"
python3 -B "$hub/sensitivity.py" "$r" "$t" "$d" | diff -u "$hub/sensitivity.json" -
```

[Сравнение](compare_replay.py) требует одинаковый состав файлов в results, одинаковые ключи, формы, типы и значения массивов NPZ и побайтовое совпадение остальных файлов результатов. Время работы, журналы процессов и служебные поля упаковки NPZ не входят в сравнение. [Первый запуск](run.json) и [изолированный повтор](replay-run.json) шли одновременно с одинаковыми семенами. [Совпадение](replay.log) измеряет вычислительную воспроизводимость и не увеличивает статистическую выборку.

В [журнале тестов](checks.log) режим Git испытан на изолированном дереве с локальными ссылками. Количество файлов общей папки там указано до добавления документации и журнала тестов. Конечный состав определяет опись. Удалённые версии и идентификаторы объектов GitHub сверялись отдельно.

## Подробные инструкции

- [D-routing-13](https://github.com/Mitronomik/IPVP/blob/d3b43499d413dba5f7b2cfdc27d7d814d7a7cb7a/development/D-routing-13-20261230/REPLAY.md) — архив для обучения, прогнозы, кандидаты и оплата поиска.
- [D-temporal-13](https://github.com/Mitronomik/IPVP/blob/38fc7150afa1729cd3f3e665c625c5e7c91e011a/development/D-temporal-13-20261230/REPLAY.md) — восстановление адресов, длин и сигналов обучения.
- [B-depth-13](https://github.com/Mitronomik/IPVP/blob/ccd4d613e6ba83cb90305e20408f77f98175d59c/cycles/B-depth-13-20261230/REPLAY.md) — восстановление отдельных предъявлений, порогов и исходов по сохранённым данным.
