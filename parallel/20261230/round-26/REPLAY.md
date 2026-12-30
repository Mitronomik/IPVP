# Проверка и воспроизведение H26

Из корня полного клона IPVP с объектами пяти веток этапа, D-choice и D-invest. Нужны Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3 и PyTorch 2.6.0 CPU для совпадения с исходной средой. Проверки предполагают включённые assert. Другое оборудование и версии численных библиотек могут изменить округление.

## Проверить опубликованные результаты

```sh
set -e
hub=parallel/20261230/round-26
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$hub/verify.py"
python3 -B "$hub/history.py"
(cd "$hub" && python3 -B -m unittest -q)
```

[Скрипт сверки](verify.py) извлекает четыре исследования по [версиям](studies.json), проверяет описи и состав промежуточных версий, воспроизводит независимые аудиты решений и физику Life, сверяет B79 и D49 и сводные числа. Вместо Git для данных можно передать четыре уже извлечённых папки по порядку ниже. Этот режим пропускает проверку исторических версий Git и двух внешних таблиц. [history.py](history.py) требует полную историю main и D-invest. Скрипты используют Python без флага оптимизации.

## Получить первичные данные заново

Создайте новый каталог в том же сеансе. Папка D-choice использует соседние импорты Life. Не меняйте относительную структуру при распаковке.

```sh
tmp=$(mktemp -d)
echo "$tmp"
ref=057ba537996403df388aae0e173026518d95babb
git archive "$ref" development/D-choice-data-20261230 imports/life-02/20261229 imports/life-h17/20261230 imports/life-h18/20261230 imports/life-h19/20261230 imports/life-h20/20261230 | tar -x -C "$tmp"
choice="$tmp/development/D-choice-data-20261230"
git archive 2f308765ddda3d3b1849d43668616729dcd9c87a imports/life-h21/20261230 | tar -x -C "$tmp"
life21="$tmp/imports/life-h21/20261230"
git archive e018600cca12ba3b0824abab0d42633f82b45a4d cycles/B-depth-21-20261230 | tar -x -C "$tmp"
depth21="$tmp/cycles/B-depth-21-20261230"
git archive 10a5dce0f8c038afa244915aed14519abdb2a4c7 imports/life-h22/20261230 | tar -x -C "$tmp"
life22="$tmp/imports/life-h22/20261230"
git archive 63c3dc4d59e2e002ad2f3c9bb2881a3d4c124b16 cycles/B-depth-22-20261230 | tar -x -C "$tmp"
depth22="$tmp/cycles/B-depth-22-20261230"
git archive 52f782e690c382e9c59d8948451792d390d194a8 cycles/B-depth-23-20261230 | tar -x -C "$tmp"
depth23="$tmp/cycles/B-depth-23-20261230"
git archive 193c03da06b9c9650c5d75cd0b876f739f6eb916 cycles/B-depth-24-20261230 | tar -x -C "$tmp"
depth24="$tmp/cycles/B-depth-24-20261230"
git archive 1c92518691aa3c348f81e044755fb5ff92381650 imports/life-h25/20261230 | tar -x -C "$tmp"
life25="$tmp/imports/life-h25/20261230"
git archive 321d52c2ee59f79cbdd6f50f5bf99a60c5d5426e cycles/B-depth-25-20261230 | tar -x -C "$tmp"
depth25="$tmp/cycles/B-depth-25-20261230"
git archive 840b51cd13115463c26dac34bf2a27b27fff2247 imports/life-h26/20261230 | tar -x -C "$tmp"
life="$tmp/imports/life-h26/20261230"
git archive c688164cce3a0b61d62b2c6ab496a33736164717 development/D-routing-26-20261230 | tar -x -C "$tmp"
route="$tmp/development/D-routing-26-20261230"
git archive db4801cdf51fc40075979abf920a3326601a4264 development/D-temporal-26-20261230 | tar -x -C "$tmp"
time="$tmp/development/D-temporal-26-20261230"
git archive 97fd66032a46fa59f103548e119f7ecf16ff7337 cycles/B-depth-26-20261230 | tar -x -C "$tmp"
depth="$tmp/cycles/B-depth-26-20261230"
python3 -B "$hub/launch.py" "$choice" "$life21" "$life22" "$life25" "$depth21" "$depth22" "$depth23" "$depth24" "$depth25" "$life" "$route" "$time" "$depth" --output "$tmp/repeat"
python3 -B "$hub/compare_replay.py" "$life" "$route" "$time" "$depth" "$tmp/repeat"
python3 -B "$depth/rebuild26.py" "$choice" "$depth25" "$depth/results"
python3 -B "$hub/collect.py" "$life" "$route" "$time" "$depth"
python3 -B "$hub/stream/stream.py" "$tmp/stream"
python3 -B "$hub/stream/audit.py" "$tmp/stream"
python3 -B -c 'from pathlib import Path as P; import sys; sys.path.insert(0,sys.argv[1]); from compare_replay import compare; print(compare(P(sys.argv[1])/"stream/results",P(sys.argv[2])))' "$hub" "$tmp/stream"
```

[Первая серия](run.json) отражает Life и два параллельных анализа. Первичный B-depth шёл отдельным процессом. При общем повторе Life и B-depth стартовали параллельно, анализы получили новые траектории. [Сравнение](replay.log) проверяет поэлементно формы, типы и значения массивов, а также точное совпадение остальных файлов результатов. Время ZIP не служит критерием. Параметры, порядок и версии H26-C сохранены в [stream/](stream/) и [supplement.json](supplement.json).

До потери соединения с рабочей машиной завершены первичные опыты и полные повторы. Первичные архивы опубликованы до отключения. [Журнал проверок](checks.log) разделяет пройденные тесты и окончательные сборочные проверки, для которых повторное исполнение Python недоступно. Файлы восстановления из GitHub не заменяют независимую внешнюю репликацию.

[Life-H26](https://github.com/Mitronomik/IPVP/blob/840b51cd13115463c26dac34bf2a27b27fff2247/imports/life-h26/20261230/REPLAY.md) · [D-routing-26](https://github.com/Mitronomik/IPVP/blob/c688164cce3a0b61d62b2c6ab496a33736164717/development/D-routing-26-20261230/REPLAY.md) · [D-temporal-26](https://github.com/Mitronomik/IPVP/blob/db4801cdf51fc40075979abf920a3326601a4264/development/D-temporal-26-20261230/REPLAY.md) · [B-depth-26](https://github.com/Mitronomik/IPVP/blob/97fd66032a46fa59f103548e119f7ecf16ff7337/cycles/B-depth-26-20261230/REPLAY.md)
