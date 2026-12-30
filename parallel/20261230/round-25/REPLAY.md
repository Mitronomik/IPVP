# Проверка и воспроизведение H25

Из корня полного клона IPVP с объектами пяти веток этапа, D-choice и D-invest. Нужны Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3 и PyTorch 2.6.0 CPU для совпадения с исходной средой. Проверки предполагают включённые assert. Другое оборудование и версии численных библиотек могут изменить округление.

## Проверить опубликованные результаты

```sh
set -e
hub=parallel/20261230/round-25
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -q)
```

[Проверяющий скрипт](verify.py) извлекает четыре пакета во временные папки по [версиям Git](studies.json). Сверяет контрольные суммы и состав версий протокола, кода и исходных результатов с итогами. Повторно считает [таблицы B77, B78 и D48](references.json), проверяет физику Life, решения и статистику четырёх исследований и H25-S. В verify.py можно указать вместо Git четыре пути в порядке Life, D-routing, D-temporal, B-depth. Тогда исторические версии и исходные таблицы B77, B78 и D48 из Git не проверяются.

## Воспроизвести от обучения до сводных чисел

Продолжайте в том же сеансе. Для каждого повтора нужен новый временный каталог.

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
life="$tmp/imports/life-h25/20261230"
git archive bac3457f39e2f492e2928dbee7dcd082da4dfcba development/D-routing-25-20261230 | tar -x -C "$tmp"
route="$tmp/development/D-routing-25-20261230"
git archive cabf8be52741a85d0e710e513b0b70e0d99f36bb development/D-temporal-25-20261230 | tar -x -C "$tmp"
time="$tmp/development/D-temporal-25-20261230"
git archive 321d52c2ee59f79cbdd6f50f5bf99a60c5d5426e cycles/B-depth-25-20261230 | tar -x -C "$tmp"
depth="$tmp/cycles/B-depth-25-20261230"
python3 -B "$hub/launch.py" "$choice" "$life21" "$life22" "$depth21" "$depth22" "$depth23" "$depth24" "$life" "$route" "$time" "$depth" --output "$tmp/repeat"
python3 -B "$hub/compare_replay.py" "$life" "$route" "$time" "$depth" "$tmp/repeat"
python3 -B "$hub/transfer/transfer.py" "$choice" "$life21" "$life22" "$life" "$tmp/supplement"
python3 -B -c 'from pathlib import Path as P; import sys; sys.path.insert(0,sys.argv[1]); from compare_replay import compare; print(compare(P(sys.argv[1])/"transfer/results",P(sys.argv[2])))' "$hub" "$tmp/supplement"
python3 -B "$depth/rebuild25.py" "$choice" "$depth24" "$depth/results"
python3 -B "$hub/collect.py" "$life" "$route" "$time" "$depth" > "$tmp/summary.json"
cmp "$hub/summary.json" "$tmp/summary.json"
```

[Первичный журнал](run.json) отражает Life и два параллельных анализа. Ветка B-depth шла отдельным процессом и имеет [свой журнал](https://github.com/Mitronomik/IPVP/blob/321d52c2ee59f79cbdd6f50f5bf99a60c5d5426e/cycles/B-depth-25-20261230/run.log). При [общем повторе](repetition.json) B-depth и Life запущены параллельно, затем оба анализа прочитали новые записи Life. Сверка [733 массивов](replay.log) и [54 дополнительных](transfer/replay.log) по именам, типам, размерам и значениям, JSON и обычные таблицы по байтам. Даты в заголовках ZIP не используются как метрика воспроизводимости. Независимая реконструкция физики B-depth выполняется отдельно, команда выше.

[Журнал проверок](checks.log) включает запуск из экспортированных папок и тест чтения временных деревьев Git с тем же содержимым и локальными идентификаторами. После прохождения тестов добавлен сам журнал и обновлена опись. Идентификаторы реальных версий приведены в [studies.json](studies.json). У [H25-S](transfer/README.md) собственные протокол, код и результаты.

[Инструкция Life-H25](https://github.com/Mitronomik/IPVP/blob/1c92518691aa3c348f81e044755fb5ff92381650/imports/life-h25/20261230/REPLAY.md) · [Инструкция D-routing-25](https://github.com/Mitronomik/IPVP/blob/bac3457f39e2f492e2928dbee7dcd082da4dfcba/development/D-routing-25-20261230/REPLAY.md) · [Инструкция D-temporal-25](https://github.com/Mitronomik/IPVP/blob/cabf8be52741a85d0e710e513b0b70e0d99f36bb/development/D-temporal-25-20261230/REPLAY.md) · [Инструкция B-depth-25](https://github.com/Mitronomik/IPVP/blob/321d52c2ee59f79cbdd6f50f5bf99a60c5d5426e/cycles/B-depth-25-20261230/REPLAY.md)
