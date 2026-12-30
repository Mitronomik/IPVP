# Проверка и воспроизведение H22

Команды выполняются из корня полного клона IPVP с объектами всех ветвей из [описи](studies.json) и [D-choice](https://github.com/Mitronomik/IPVP/tree/057ba537996403df388aae0e173026518d95babb/development/D-choice-data-20261230). Для совпадения с исходным запуском использованы Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3 и PyTorch 2.6.0 CPU. У проверяющих скриптов должны работать assert. Другое оборудование и порядок вычислений могут менять результаты округления.

## Проверить опубликованный результат без переобучения

```sh
set -e
hub=parallel/20261230/round-22
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -q)
```

[verify.py](verify.py) сверяет контрольные суммы и состав каждого снимка Git с регистрацией, кодом и первичными результатами. Во временных каталогах запускает независимую проверку физики, памяти, нейронных прогнозов, маршрутов, расходов, переноса весов и статистических решений. Для H22-S [collect.py](collect.py) воспроизводит смену качества указателя и все решения на обеих панелях.

## Повторить расчёт на закреплённых версиях

Продолжение предыдущего блока. Нужен свежий каталог назначения. Параметр --output сохраняет исходные результаты.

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
life="$tmp/imports/life-h22/20261230"
git archive 8761e7859da051c1247c3529350299cc76e21be5 development/D-routing-22-20261230 | tar -x -C "$tmp"
route="$tmp/development/D-routing-22-20261230"
git archive 60be04dfecc448f0395cea8b2026b94371920f39 development/D-temporal-22-20261230 | tar -x -C "$tmp"
time="$tmp/development/D-temporal-22-20261230"
git archive 63c3dc4d59e2e002ad2f3c9bb2881a3d4c124b16 cycles/B-depth-22-20261230 | tar -x -C "$tmp"
depth="$tmp/cycles/B-depth-22-20261230"
python3 -B "$hub/verify.py" "$life" "$route" "$time" "$depth" "$life21/results"
for study in "$life" "$route" "$time" "$depth"
do
    (cd "$study" && python3 -B -m unittest -q)
done
python3 -B "$hub/launch.py" "$choice" "$life21" "$depth21" "$life" "$route" "$time" "$depth" --output "$tmp/repeat"
python3 -B "$hub/compare_replay.py" "$life" "$route" "$time" "$depth" "$tmp/repeat"
python3 -B "$depth/rebuild22.py" "$choice" "$depth21" "$depth/results"
python3 -B "$hub/followup.py" "$life" "$life21" "$tmp/paired"
python3 -B - "$hub" "$tmp" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from compare_replay import compare
print("Matched H22-S arrays",compare(Path(sys.argv[1])/'paired',Path(sys.argv[2])/'paired'))
PY
```

## Границы проверки

- [Сверка повтора](replay.log) даёт 112 + 36 + 28 + 267 = 443 массива и все прочие первичные результаты. Отдельно повторены 16 массивов дополнительной проверки и сводка. Одно и то же случайное состояние даёт проверку воспроизводимости программы. Вторая панель использует другие старты.
- [Общая проверка](checks.log) включает 74 модульных теста, контрольные суммы и два способа чтения пакета. Для проверки команд Git локально построены временные деревья с тем же содержимым, что и у опубликованных версий. При передаче пяти путей проверяющий пропускает извлечение из Git. В обоих случаях он заново сверяет статистику, физику, решения и сводку. Сам файл журнала и пересчитанная опись добавлены по завершении проверок.
- Папка H22 не содержит дубликатов всех исходных данных H17–H21. Доступны точные версии, исходные команды и форматы восстановления. Необходимые для полного расчёта каталоги перечислены выше. Для аудита самого D-choice на 31 источнике см. [отдельное описание](https://github.com/Mitronomik/IPVP/blob/057ba537996403df388aae0e173026518d95babb/development/D-choice-data-20261230/DATA.md).
- [Life](https://github.com/Mitronomik/IPVP/tree/10a5dce0f8c038afa244915aed14519abdb2a4c7/imports/life-h22/20261230/REPLAY.md), [D-routing](https://github.com/Mitronomik/IPVP/tree/8761e7859da051c1247c3529350299cc76e21be5/development/D-routing-22-20261230/REPLAY.md), [D-temporal](https://github.com/Mitronomik/IPVP/tree/60be04dfecc448f0395cea8b2026b94371920f39/development/D-temporal-22-20261230/REPLAY.md) и [B-depth](https://github.com/Mitronomik/IPVP/tree/63c3dc4d59e2e002ad2f3c9bb2881a3d4c124b16/cycles/B-depth-22-20261230/REPLAY.md) содержат команды для отдельных проверок, в том числе выгрузок таблиц.
