# Проверка и воспроизведение H21

Команды выполняются из корня полного клона IPVP с объектами всех ветвей из [описи](studies.json) и [D-choice](https://github.com/Mitronomik/IPVP/tree/057ba537996403df388aae0e173026518d95babb/development/D-choice-data-20261230). Для совпадения с исходным запуском использованы Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3 и PyTorch 2.6.0 CPU. У проверяющих скриптов должны работать assert. Другое оборудование и порядок вычислений могут менять результаты округления.

## Проверить опубликованный результат без переобучения

```sh
set -e
hub=parallel/20261230/round-21
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -q)
```

[verify.py](verify.py) сверяет контрольные суммы и состав каждого снимка Git с регистрацией, кодом и первичными результатами. Во временных каталогах запускает независимую проверку физики, памяти, нейронных прогнозов, маршрутов, расходов, переноса весов и статистических решений. Для H21-P [collect.py](collect.py) пересчитывает траектории, ограничение на расход и семь парных проверок по каждой панели.

## Повторить расчёт на закреплённых версиях

Продолжение предыдущего блока. Нужен свежий каталог назначения. Параметр --output сохраняет исходные результаты.

```sh
tmp=$(mktemp -d)
echo "$tmp"
ref=057ba537996403df388aae0e173026518d95babb
git archive "$ref" development/D-choice-data-20261230 imports/life-02/20261229 imports/life-h17/20261230 imports/life-h18/20261230 imports/life-h19/20261230 imports/life-h20/20261230 | tar -x -C "$tmp"
choice="$tmp/development/D-choice-data-20261230"
git archive 2f308765ddda3d3b1849d43668616729dcd9c87a imports/life-h21/20261230 | tar -x -C "$tmp"
life="$tmp/imports/life-h21/20261230"
git archive 500c2454b7f23fa1fb1b2762f0b06a7837e08751 development/D-routing-21-20261230 | tar -x -C "$tmp"
route="$tmp/development/D-routing-21-20261230"
git archive d9cbd0ab073175721ef04a5c2b478f6055a1ac17 development/D-temporal-21-20261230 | tar -x -C "$tmp"
time="$tmp/development/D-temporal-21-20261230"
git archive e018600cca12ba3b0824abab0d42633f82b45a4d cycles/B-depth-21-20261230 | tar -x -C "$tmp"
depth="$tmp/cycles/B-depth-21-20261230"
python3 -B "$hub/verify.py" "$life" "$route" "$time" "$depth" "$tmp/imports/life-h20/20261230/results/models.npz"
for study in "$life" "$route" "$time" "$depth"
do
    (cd "$study" && python3 -B -m unittest -q)
done
python3 -B "$hub/launch.py" "$choice" "$life" "$route" "$time" "$depth" --output "$tmp/repeat"
python3 -B "$hub/compare_replay.py" "$life" "$route" "$time" "$depth" "$tmp/repeat"
python3 -B "$depth/rebuild21.py" "$choice" "$depth/results"
python3 -B "$hub/followup.py" "$life" "$choice" "$tmp/transfer"
python3 -B - "$hub" "$tmp" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from compare_replay import compare
print("Matched H21-P arrays",compare(Path(sys.argv[1])/'transfer',Path(sys.argv[2])/'transfer'))
PY
```

Воспроизведение H21 требует перечисленных частей D-choice. Для полной перепроверки 31 исходного манифеста самого набора D-choice используется его полный срез по [отдельной инструкции](https://github.com/Mitronomik/IPVP/blob/057ba537996403df388aae0e173026518d95babb/development/D-choice-data-20261230/DATA.md). В H21 сохранён [журнал проверки источника](source-audit.log).

## Журналы и границы

- [Первоначальный запуск](run.json) отражает Life и две зависимые ветки. Независимый B-depth был запущен отдельно со своим [журналом](https://github.com/Mitronomik/IPVP/blob/e018600cca12ba3b0824abab0d42633f82b45a4d/cycles/B-depth-21-20261230/run.log). При первом вызове общего запуска проверка существующего каталога B-depth остановила запуск до начала обучения Life. В режиме --in-place уже выполненная ветка исключена из запуска и проверки пустой папки, остальные три каталога защищены от перезаписи.
- [Повтор](repetition.json) запускает Life и B-depth параллельно, затем оба анализа траекторий вместе. [Сравнение](replay.log) проверяет все 278 массивов в results по именам, типам, формам и значениям, остальные файлы этого каталога побайтно. Вспомогательные журналы времени не сравниваются. Для [H21-P](transfer.log) полностью совпали 44 массива и сводка. Повтор с теми же случайными числами проверяет воспроизводимость программы. Научное подтверждение относится к разным панелям.
- [Журнал общей проверки](checks.log) включает 90 тестов и проверку чтения истории на временных деревьях Git из тех же файлов. Удалённые версии исследовательских папок зафиксированы в [studies.json](studies.json). Выполнение из пяти переданных путей обходит только восстановление истории Git, сохраняя проверку результатов эксперимента и контрольных сумм.
- Случайные ключи и код генерации хранятся вместе с исходами. Физические входы основного опыта восстанавливаются также независимо [без импортов IPVP](https://github.com/Mitronomik/IPVP/blob/2f308765ddda3d3b1849d43668616729dcd9c87a/imports/life-h21/20261230/physics21.py). H21-P хранит входы выбора и матрицы потерь, исходные команды и веса D0 восстанавливает детерминированный генератор. Обучающие данные из D-choice остаются в своём зафиксированном коммите.
