# Воспроизведение этапа 12

[Общий вывод](README.md) · [Опись](SHA256SUMS) · [Идентификаторы версий, описи и число файлов](studies.json)

Выполнять из корня полной копии IPVP с веткой main и историей трёх указанных веток. Смена текущей ветки для пересчёта не нужна. Расчёты выполнены на macOS arm64, Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, PyTorch 2.6.0 CPU. Нужен обычный запуск Python с включёнными проверками. В другой среде возможны отличия при округлении и близких оценках. Предполагается чистое окружение без переменных IPVP_* для переопределения путей.

## Проверка без обучения

```sh
hub=parallel/20261229/round-12
export KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -v test_recheck.py)
```

[verify.py](verify.py) сверяет SHA-256 по описям, извлекает файлы по зафиксированным версиям через git show, сравнивает протокол, код, исправление и результаты с соответствующими ранними записями. [recheck.py](recheck.py) заново собирает парные сравнения из записей экспериментов без импорта симуляторов или контроллеров. [compare_scores.py](compare_scores.py) сверяет результаты с отчётами веток. [plot.py](plot.py) восстанавливает рисунок по сводке. При трёх аргументах verify.py читает каталоги исследований в порядке выбора поиска, памяти, сбора опыта. В этом режиме проверяются описи и расчёты без сравнения версий в Git.

Если объекты не найдены в неполной копии, в обычном клоне с origin можно получить ветки командой `git fetch origin ipvp-d-routing-20261229 ipvp-d-temporal-20261229 ipvp-b-depth-20261229`. Для поверхностного клона потребуется также история до исходных фиксаций.

## Новый запуск всех трёх опытов

Эти команды продолжают предыдущий блок. Они не заменяют опубликованные результаты. Временный каталог остаётся для проверки. Берём общие зависимости D из ветки поиска, собственные файлы памяти и пополнения опыта из их веток. Для каждого опыта нужны предыдущие этапы с кодом или весами.

```sh
set -e
base=$(mktemp -d)
echo "$base"
git archive c811e55310b48632a739c8bee8a19ce984a70058 development tools/verify.py | tar -x -C "$base"
git archive 35e85cc24a4a9eaee76e10cc2df8faa5b9cc4d85 development/D-temporal-04-20261229 development/D-temporal-06-20261229 development/D-temporal-07-20261229 development/D-temporal-08-20261229 development/D-temporal-09-20261229 development/D-temporal-10-20261229 development/D-temporal-11-20261229 development/D-temporal-12-20261229 | tar -x -C "$base"
git archive a4f398240a4e8d13d31a8f81be6d73c190129558 cycles/B-depth-01-20261229 cycles/B-depth-04-20261229 cycles/B-depth-05-20261229 cycles/B-depth-06-20261229 cycles/B-depth-07-20261229 cycles/B-depth-08-20261229 cycles/B-depth-09-20261229 cycles/B-depth-10-20261229 cycles/B-depth-11-20261229 cycles/B-depth-12-20261229 | tar -x -C "$base"
r="$base/development/D-routing-12-20261229"
t="$base/development/D-temporal-12-20261229"
d="$base/cycles/B-depth-12-20261229"
python3 -B "$hub/verify.py" "$r" "$t" "$d"
python3 -B "$hub/launch_corrected.py" "$r" "$t" "$d" --output "$base/repeat"
python3 -B "$hub/compare_replay.py" "$r" "$t" "$d" "$base/repeat"
python3 -B "$hub/recheck.py" "$base/repeat/D-routing-12" "$base/repeat/D-temporal-12" "$base/repeat/B-depth-12" > "$base/recomputed.json"
diff -u "$hub/summary.json" "$base/recomputed.json"
```

[compare_replay.py](compare_replay.py) сравнивает набор файлов в results, имена массивов, их формы, типы и значения. Для остальных файлов результатов требуется побайтовое совпадение. Время, журналы процессов и служебные поля упаковки NPZ в сравнение не входят. Повтор с теми же начальными значениями проверяет вычислительную воспроизводимость. Он не увеличивает статистическую выборку.

## Первоначальная остановка

[Первый запуск](run.json) и первый отдельный повтор завершили все 46 блоков D-routing, но остановились до записи его summary.json. В [первом журнале](https://github.com/Mitronomik/IPVP/blob/192c849201b2c4e41c1953ab451bc2f82a828ad2/development/D-routing-12-20261229/run.log) и [журнале повтора](first-repeat-routing.log) из трассировки убраны локальные пути. Первоначальная программа [launch.py](launch.py) сохранена для истории. Для полного повтора используйте [launch_corrected.py](launch_corrected.py). Отличается только запускаемый файл D-routing.

[Поправка](https://github.com/Mitronomik/IPVP/blob/288de83cfa201fa6b710d09cc07cc142ee3619be/development/D-routing-12-20261229/finalize12.py) допускает ровно следующее представимое число выше 0,1 у вспомогательных средних d0 и b0. Только в копии для проверки диапазона этот избыток снимается. Первый комплект массивов и его повтор досчитаны с --finish. [Итог их сравнения](first-repeat.log) относится к данным после досчёта. Отдельно выполнен полный повтор с нуля с исправленной проверкой. [Завершение процессов](replay-run.json) · [Сравнение результатов](replay.log).

В [журнале тестов](checks.log) режим чтения Git проверен на изолированном дереве с локальными ссылками. Количество файлов общей папки там относится к этапу тестирования до добавления журналов и отчёта. Окончательный состав указан в SHA256SUMS. Сверка публикаций с GitHub выполнялась отдельно.

## Подробные инструкции и форматы

- [D-routing-12](https://github.com/Mitronomik/IPVP/blob/c811e55310b48632a739c8bee8a19ce984a70058/development/D-routing-12-20261229/REPLAY.md) — калибровка, параметры поиска, квоты и проверка исправления.
- [D-temporal-12](https://github.com/Mitronomik/IPVP/blob/35e85cc24a4a9eaee76e10cc2df8faa5b9cc4d85/development/D-temporal-12-20261229/REPLAY.md) — замороженные веса, история проверок и подстановка длины.
- [B-depth-12](https://github.com/Mitronomik/IPVP/blob/a4f398240a4e8d13d31a8f81be6d73c190129558/cycles/B-depth-12-20261229/REPLAY.md) — веса, детерминированное восстановление исходных предъявлений и выгрузка отдельных случаев.
