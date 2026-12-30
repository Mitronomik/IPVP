# Проверка и воспроизведение H23

Команды выполняются из корня полного клона IPVP с объектами всех ветвей из [описи](studies.json) и [D-choice](https://github.com/Mitronomik/IPVP/tree/057ba537996403df388aae0e173026518d95babb/development/D-choice-data-20261230). Для совпадения с исходным запуском использованы Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3 и PyTorch 2.6.0 CPU. У проверяющих скриптов должны работать assert. Другое оборудование и порядок вычислений могут менять результаты округления.

## Проверить опубликованный результат без переобучения

```sh
set -e
hub=parallel/20261230/round-23
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -q)
```

[verify.py](verify.py) сверяет контрольные суммы и состав каждого снимка Git с регистрацией, кодом и первичными результатами. Во временных каталогах запускает независимую проверку физики, памяти, нейронных прогнозов, маршрутов, расходов, переноса весов и статистических решений. Для H23-S [check_shift.py](check_shift.py) воспроизводит решения в трёх режимах диагностики. В режиме с Git [references.py](references.py) также заново считывает таблицы параллельных исследований B75 и D45.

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
life22="$tmp/imports/life-h22/20261230"
git archive 63c3dc4d59e2e002ad2f3c9bb2881a3d4c124b16 cycles/B-depth-22-20261230 | tar -x -C "$tmp"
depth22="$tmp/cycles/B-depth-22-20261230"
git archive ad1bfd504fdc11f3687449d07668d2f2cb26f9bd imports/life-h23/20261230 | tar -x -C "$tmp"
life="$tmp/imports/life-h23/20261230"
git archive 1a53e303b3ebeb9163aea3eda489ef9cfb81bf33 development/D-routing-23-20261230 | tar -x -C "$tmp"
route="$tmp/development/D-routing-23-20261230"
git archive a32507db1e8fb2cfaa5fd0b6fd0cf10996d24908 development/D-temporal-23-20261230 | tar -x -C "$tmp"
time="$tmp/development/D-temporal-23-20261230"
git archive 52f782e690c382e9c59d8948451792d390d194a8 cycles/B-depth-23-20261230 | tar -x -C "$tmp"
depth="$tmp/cycles/B-depth-23-20261230"
python3 -B "$hub/verify.py" "$life" "$route" "$time" "$depth" "$life21/results" "$life22/results"
for study in "$life" "$route" "$time" "$depth"
do
    (cd "$study" && python3 -B -m unittest -q)
done
python3 -B "$hub/launch.py" "$choice" "$life21" "$life22" "$depth21" "$depth22" "$life" "$route" "$time" "$depth" --output "$tmp/repeat"
python3 -B "$hub/compare_replay.py" "$life" "$route" "$time" "$depth" "$tmp/repeat"
python3 -B "$depth/rebuild23.py" "$choice" "$depth21" "$depth/results"
python3 -B "$hub/shift.py" "$choice" "$life21" "$life22" "$life" "$tmp/shift"
python3 -B "$hub/check_shift.py" "$tmp/shift" "$life21/results" "$life22/results" "$life/results"
python3 -B - "$hub" "$tmp" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from compare_replay import compare
print("Matched H23-S arrays",compare(Path(sys.argv[1])/'shift',Path(sys.argv[2])/'shift'))
PY
```

## Результат проверки

- [Сверка основного повтора](replay.log) даёт 160 + 58 + 60 + 327 = 605 массивов и все прочие первичные результаты. Отдельно совпали [36 массивов](shift_replay.log) и сводка дополнительных испытаний. У повторного расчёта те же случайные состояния. Две научные панели в каждом протоколе используют разные старты.
- [Общая проверка](checks.log) включает 72 модульных теста и два способа чтения пакета. Для проверки команд Git локально построены временные деревья с тем же содержимым, что и у опубликованных версий. При передаче шести путей проверяющий пропускает извлечение из Git и сверку исходных таблиц B75 и D45. В обоих случаях он заново сверяет статистику, физику, решение контроллера и сводку. Сам файл журнала и пересчитанная опись добавлены по завершении проверок.
- В [sources.json](sources.json) указан первый код Life-H23, в [studies.json](studies.json) поля original и code различают первую и исправленную версии. Первая остановилась на исчерпанном лимите в диагностике. Её журнал, исходник и сверка семи уже записанных файлов доступны в [описании исправления](https://github.com/Mitronomik/IPVP/tree/ad1bfd504fdc11f3687449d07668d2f2cb26f9bd/imports/life-h23/20261230/CHANGE.md).
- Снимки D-choice, H21 и H22 не дублируются в этом каталоге. В другие папки IPVP не вносятся изменения при повторе. Для проверки исходного набора D-choice по 31 источнику есть [отдельная инструкция](https://github.com/Mitronomik/IPVP/blob/057ba537996403df388aae0e173026518d95babb/development/D-choice-data-20261230/DATA.md).
- [Life](https://github.com/Mitronomik/IPVP/tree/ad1bfd504fdc11f3687449d07668d2f2cb26f9bd/imports/life-h23/20261230/REPLAY.md), [D-routing](https://github.com/Mitronomik/IPVP/tree/1a53e303b3ebeb9163aea3eda489ef9cfb81bf33/development/D-routing-23-20261230/REPLAY.md), [D-temporal](https://github.com/Mitronomik/IPVP/tree/a32507db1e8fb2cfaa5fd0b6fd0cf10996d24908/development/D-temporal-23-20261230/REPLAY.md) и [B-depth](https://github.com/Mitronomik/IPVP/tree/52f782e690c382e9c59d8948451792d390d194a8/cycles/B-depth-23-20261230/REPLAY.md) содержат команды для отдельных проверок и таблиц.
