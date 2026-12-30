# Воспроизведение H18

Из корня полного клона IPVP с объектами всех веток. Проверено на Python 3.12.10 с NumPy 2.1.3, SciPy 1.15.3 и PyTorch 2.6.0 CPU. Между платформами возможны численные различия. Оставить assert включёнными.

## Проверить результаты без обучения

```sh
set -e
hub=parallel/20261230/round-18
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -v)
```

[verify.py](verify.py) восстанавливает каталоги из точных версий Git, сверяет неизменность и состав протоколов, программ, первичных данных и отчётов. Проверяет суммы и независимо пересчитывает решения, сравнения и сводку. При передаче пяти готовых папок в порядке Life, Routing, Temporal, Depth, Open-M-P18 сверяются выгруженные копии без проверки истории.

## Повторить расчёт в отдельном каталоге

Продолжение предыдущего блока. Команды не перезаписывают исходные результаты.

```sh
tmp=$(mktemp -d)
echo "$tmp"
git archive 1a5092694d430a4ca9841b872bfc6ab4835a5b57 imports/life-02/20261229 imports/life-h17/20261230 imports/life-h18/20261230 | tar -x -C "$tmp"
life="$tmp/imports/life-h18/20261230"
git archive e5e4756430e3331f832924531cb9eb6eb63bbd88 development/D-routing-18-20261230 | tar -x -C "$tmp"
route="$tmp/development/D-routing-18-20261230"
git archive 94fef5e9771574f8d8960c345e120de0725b007a development/D-temporal-18-20261230 | tar -x -C "$tmp"
time="$tmp/development/D-temporal-18-20261230"
git archive 0532a0cd411cd4b0366de222e54f5c90d1569464 cycles/B-depth-18-20261230 | tar -x -C "$tmp"
depth="$tmp/cycles/B-depth-18-20261230"
d0="$tmp/imports/life-02/20261229/D-open/development/D-20261228-01/d0.py"
python3 -B "$hub/launch.py" "$life" "$route" "$time" "$depth" --output "$tmp/repeat" --workers 3
python3 -B "$hub/compare_replay.py" "$life" "$route" "$time" "$depth" "$tmp/repeat"
python3 -B "$depth/replay_states.py" "$life/results" "$d0"
python3 -B "$hub/cost.py" "$life" "$tmp/extra"
python3 -B -c "from pathlib import Path as P; import sys; sys.path.insert(0,'$hub'); from compare_replay import compare; print(compare(P('$hub/cost-results'),P('$tmp/extra')))"
```

[Первый запуск](run.json) использовал 4 процесса, [повтор](repetition.json) — 3. После Life три проверки стартовали параллельно. [Сравнение](replay.log) требует точного совпадения значений, типов, формы и имён всех 174 массивов и содержимого остальных файлов в results. Дополнительная диагностика H18-P вынесена в cost-results. [Журнал общей проверки](checks.log) включает испытание чтения локальных копий через промежуточные деревья Git. Число файлов общей папки в нём отражает состав на момент до добавления самого журнала. Удалённые версии проверялись отдельно.

## Пилот и исходные версии

[Open-M-P18](https://github.com/Mitronomik/IPVP/blob/4dec84587e98325f2dbf63fd354eb1cec2a4b1e0/development/D-open-M-H18-check-20261230/PILOT.md) использует отдельное дерево с предшествующими реализациями Open. В нём приведены команды повторения, проверка 26 файлов пилота и описание сбоя запуска нескольких процессов. На данной машине пилот запускался через serial.py. Сценарий прямого повтора из корня клона после предыдущего блока

```sh
mkdir "$tmp/open"
git archive 4dec84587e98325f2dbf63fd354eb1cec2a4b1e0 development tools | tar -x -C "$tmp/open"
(cd "$tmp/open/development/D-open-M-H18-check-20261230" && python3 -B serial.py "$tmp/pilot-repeat" && python3 -B audit_pilot.py "$tmp/pilot-repeat" && diff -qr results "$tmp/pilot-repeat")
```

[Опись пилота](pilot.json) · [Четыре исследования](studies.json) · [Регистрация H18](https://github.com/Mitronomik/IPVP/commit/f2a929b0e57cc09a06d766f7d2b2811d66a0c74c) · [Дополнительная диагностика](https://github.com/Mitronomik/IPVP/commit/8aa8c2eebdedff3caf06a6f45cafb0fdcd80011f).

- [Life-H18](https://github.com/Mitronomik/IPVP/tree/1a5092694d430a4ca9841b872bfc6ab4835a5b57/imports/life-h18/20261230) · [протокол](https://github.com/Mitronomik/IPVP/blob/033c71cb1f7bf5011f4b034c9e318c8c7c7eba0f/imports/life-h18/20261230/PROTOCOL.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/225fb39cc209fe00eb016b02f71420b8f4a64198/imports/life-h18/20261230/results)
- [D-routing-18](https://github.com/Mitronomik/IPVP/tree/e5e4756430e3331f832924531cb9eb6eb63bbd88/development/D-routing-18-20261230) · [протокол](https://github.com/Mitronomik/IPVP/blob/ec1f9ea93eb797254cfa1a178b67a0d898f6785c/development/D-routing-18-20261230/PROTOCOL.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/a98edbb2b370e75aca0333ece480b52cccdd85b1/development/D-routing-18-20261230/results)
- [D-temporal-18](https://github.com/Mitronomik/IPVP/tree/94fef5e9771574f8d8960c345e120de0725b007a/development/D-temporal-18-20261230) · [протокол](https://github.com/Mitronomik/IPVP/blob/a727de6af437f0f0e447d60ca62d2ec293e3eaeb/development/D-temporal-18-20261230/PROTOCOL.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/203bf7a45b788bfedc8b9a650519cc54e3de059a/development/D-temporal-18-20261230/results)
- [B-depth-18](https://github.com/Mitronomik/IPVP/tree/0532a0cd411cd4b0366de222e54f5c90d1569464/cycles/B-depth-18-20261230) · [протокол](https://github.com/Mitronomik/IPVP/blob/31f2d571e6fe33352762701b161c0dc0e6587850/cycles/B-depth-18-20261230/PROTOCOL.md) · [первичные данные](https://github.com/Mitronomik/IPVP/tree/ee7e3699b6a17ebc1b79cee2eda8f6d2680c4008/cycles/B-depth-18-20261230/results)
