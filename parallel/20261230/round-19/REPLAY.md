# Воспроизведение H19 и H19-P

Из корня полного клона IPVP с объектами всех веток. Проверено на Python 3.12.10 с NumPy 2.1.3, SciPy 1.15.3 и PyTorch 2.6.0 CPU. Между платформами возможны численные различия. Оставить assert включёнными.

## Проверить результаты без обучения

```sh
set -e
hub=parallel/20261230/round-19
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -v)
```

[verify.py](verify.py) восстанавливает каталоги из точных версий Git, сверяет неизменность и состав протоколов, программ, первичных данных и отчётов. Проверяет суммы и независимо пересчитывает сравнения, сводку, прогнозы движения, журнал и интерактивную карту. При передаче четырёх готовых папок в порядке Life, Routing, Temporal, Depth сверяются выгруженные копии без проверки истории.

## Повторить расчёт в отдельном каталоге

Продолжение предыдущего блока. Команды создают новые каталоги и сохраняют исходные результаты.

```sh
tmp=$(mktemp -d)
echo "$tmp"
git archive 73d5d86c6c79c669d6b0f3ce712943a4f2546e3d imports/life-02/20261229 imports/life-h17/20261230 imports/life-h18/20261230 imports/life-h19/20261230 | tar -x -C "$tmp"
life="$tmp/imports/life-h19/20261230"
git archive 459df053acb0c90ca6b58ec6c3ebdc005138927e development/D-routing-19-20261230 | tar -x -C "$tmp"
route="$tmp/development/D-routing-19-20261230"
git archive 7c92805ed6e62a0b64554e8bf426fb79c6f5c814 development/D-temporal-19-20261230 | tar -x -C "$tmp"
time="$tmp/development/D-temporal-19-20261230"
git archive 84a02bc2536b96d6d1aa7b96b4d4a121ab11df2e cycles/B-depth-19-20261230 | tar -x -C "$tmp"
depth="$tmp/cycles/B-depth-19-20261230"
d0="$tmp/imports/life-02/20261229/D-open/development/D-20261228-01/d0.py"
python3 -B "$hub/launch.py" "$life" "$route" "$time" "$depth" --output "$tmp/repeat" --workers 4
python3 -B "$hub/compare_replay.py" "$life" "$route" "$time" "$depth" "$tmp/repeat"
python3 -B "$route/replay19.py" "$life/results" "$d0"
python3 -B "$depth/graph19.py" "$life/results" "$tmp/graphs"
python3 -B "$hub/twins.py" "$life" "$tmp/twins"
python3 -B -c "from pathlib import Path as P; import sys; sys.path.insert(0,'$hub'); from compare_replay import compare; print(compare(P('$hub/twins'),P('$tmp/twins')))"
```

[Первый запуск](run.json) использовал 5 процессов, [повтор](repetition.json) — 4. После Life три проверки стартовали параллельно. [Сравнение](replay.log) требует точного совпадения значений, типов, формы и имён всех 452 массивов и содержимого остальных файлов в results. Дополнительная проверка H19-P выполнена в двух копиях с четырьмя рабочими процессами. [Совпали все 42 массива](twins-replay.log). [Общая проверка](checks.log) включает испытание чтения локальных копий через промежуточные деревья Git. Число файлов общей папки в журнале отражает состав на момент до добавления самого журнала и финальных пояснений. Удалённые версии проверялись отдельно.

## Интерактивный просмотр

Сохраните [map.html](map.html) целиком и откройте в браузере. Страница работает локально без библиотек и сети. Генератор читает сохранённые результаты и шаблон viewer.html. В каждой точке показан первый из четырёх моторных стартов, сравнения в статье используют все четыре. Выбранные команды взяты из исходного архива, изображение и числовые подписи округлены. Для автоматической проверки логики интерфейса использован Node.js 22.14.0 с имитацией элементов страницы.

```sh
python3 -B "$hub/explore.py" "$life" "$tmp/map.html"
cmp "$hub/map.html" "$tmp/map.html"
node "$hub/test_viewer.js"
```

## Зафиксированные версии

[Общий план](https://github.com/Mitronomik/IPVP/commit/93340ed8015d10fb9e566d24a6d2a4f634762016) · [Дополнительная проверка](https://github.com/Mitronomik/IPVP/commit/ca136ab2cdc651b3029b58bded1230badda46e30) · [Снимки веток](studies.json).

- [Life-H19](https://github.com/Mitronomik/IPVP/tree/73d5d86c6c79c669d6b0f3ce712943a4f2546e3d/imports/life-h19/20261230) · [протокол](https://github.com/Mitronomik/IPVP/blob/3e78bd93a7583783ebab9c8813a35c76e5a92752/imports/life-h19/20261230/PROTOCOL.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/065528fcddb596cfca991528cd27779217f33866/imports/life-h19/20261230/results)
- [D-routing-19](https://github.com/Mitronomik/IPVP/tree/459df053acb0c90ca6b58ec6c3ebdc005138927e/development/D-routing-19-20261230) · [протокол](https://github.com/Mitronomik/IPVP/blob/ce352cc798813d67365af022ea0a722580af494a/development/D-routing-19-20261230/PROTOCOL.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/021f2f9b561b7bc8d659fd89e58bc180c230c5bc/development/D-routing-19-20261230/results)
- [D-temporal-19](https://github.com/Mitronomik/IPVP/tree/7c92805ed6e62a0b64554e8bf426fb79c6f5c814/development/D-temporal-19-20261230) · [протокол](https://github.com/Mitronomik/IPVP/blob/674444d6d71bb0f4301f1e06f464ce77c0341c71/development/D-temporal-19-20261230/PROTOCOL.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/e2d2670f4e0d62a8dd33621fe2958d28db89a63a/development/D-temporal-19-20261230/results)
- [B-depth-19](https://github.com/Mitronomik/IPVP/tree/84a02bc2536b96d6d1aa7b96b4d4a121ab11df2e/cycles/B-depth-19-20261230) · [протокол](https://github.com/Mitronomik/IPVP/blob/403a120a3404c7f2ffb46ef90ceca9ab75674512/cycles/B-depth-19-20261230/PROTOCOL.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/324854ddcbe19d8fb4284aa6aec90c66abc18e40/cycles/B-depth-19-20261230/results)
