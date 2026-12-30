# Воспроизведение этапа 15

[Вывод](README.md) · [Протоколы и исполнители](sources.json) · [Коммиты отчётов и контрольные суммы](studies.json) · [Опись общей папки](SHA256SUMS).

Проверено на Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, macOS arm64, по одному потоку BLAS. Оптимизацию Python не включать. Изменения библиотек могут влиять на последние разряды или близкие решения. Для проверки всех версий нужна полная копия IPVP и объекты Git четырёх веток. При необходимости получите их командой `git fetch origin ipvp-d-life-20261229 ipvp-d-routing-20261229 ipvp-d-temporal-20261229 ipvp-b-depth-20261229`.

## Проверить опубликованный результат

Из корня репозитория на main выполните команды ниже. [Проверяющая программа](verify.py) без переключения веток читает файлы по точным идентификаторам Git, сверяет хеши, сравнивает версии от протокола до отчёта, проверяет селекторы и исходы по первичным массивам, восстанавливает таблицу 360 решений, сводку и диаграмму. Для полного проигрывания градиентных шагов есть отдельная команда ниже.

```sh
set -e
hub=parallel/20261230/round-15
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -v)
```

## Выгрузить данные в отдельное дерево и повторить с нуля

Продолжение предыдущего блока. Общий симулятор сначала создаёт архив калибровки, обучения и теста. Три анализа после этого запускаются одновременно. Вспомогательный опыт H15-M использует новые веса и потоки. Не заменяйте ими первоначальные данные.

```sh
tmp=$(mktemp -d)
echo "$tmp"
git archive 92e0b8e90d977705634b877e3eddba70e7c54768 imports/life-02/20261229 imports/life-h14/20261230 imports/life-h15/20261230 | tar -x -C "$tmp"
life="$tmp/imports/life-h15/20261230"
git archive ff944b137cfcc39bf9d7c4322ac0c07e2461a6aa development/D-routing-15-20261230 | tar -x -C "$tmp"
route="$tmp/development/D-routing-15-20261230"
git archive 13469152fcfae8b69c71a399107d4b1bd2010a3d development/D-temporal-15-20261230 | tar -x -C "$tmp"
time="$tmp/development/D-temporal-15-20261230"
git archive 467275da11bd2b70596343f3f722b9ff830b0503 cycles/B-depth-15-20261230 | tar -x -C "$tmp"
depth="$tmp/cycles/B-depth-15-20261230"
python3 -B "$hub/verify.py" "$life" "$route" "$time" "$depth"
for src in "$life" "$route" "$time" "$depth"
do
    (cd "$src" && python3 -B -m unittest -v)
done
(cd "$life" && python3 -B check_states.py results)
python3 -B "$hub/launch.py" "$life" "$route" "$time" "$depth" --output "$tmp/repeat"
python3 -B "$hub/compare_replay.py" "$life" "$route" "$time" "$depth" "$tmp/repeat"
python3 -B "$life/matched15.py" "$tmp/matched"
PYTHONPATH="$hub" python3 -B -c 'from compare_replay import Path,compare,sys; print(compare(*map(Path,sys.argv[1:])))' "$life/matched" "$tmp/matched"
python3 -B "$life/audit_matched.py" "$tmp/matched"
```

В режиме четырёх папок verify.py не требует Git. Он сверяет файлы по закреплённым описям. При воспроизведении [сравнение](compare_replay.py) требует точного совпадения всех ключей, форм, типов и значений NPZ и побайтового совпадения остальных результатов. Время и служебные поля упаковки в проверку не входят.

При первой сверке повтора у программы сравнения оставались старый порядок папок и имя Life-H14. После исправления привязки каталогов тот же готовый повтор полностью совпал. В одном тесте перемена порядка строк изменила вещественный прогноз до 1,11 × 10⁻¹⁶. Для этого теста задан допуск 10⁻¹⁴. Сравнение повторов осталось точным. Код экспериментов, их выборки и критерии не менялись.

[Общий запуск](run.json) · [Изолированный повтор](replay-run.json) · [Совпадение](replay.log) · [Проверки](checks.log). Для проверки режима Git локально собраны временные деревья по этапам публикации. Подлинные версии GitHub сверены отдельно чтением файлов и идентификаторов объектов. В журнале число файлов общей папки относится к состоянию перед добавлением журнала и документации.

## Подробные инструкции

- [Life-H15](https://github.com/Mitronomik/IPVP/blob/92e0b8e90d977705634b877e3eddba70e7c54768/imports/life-h15/20261230/REPLAY.md)
- [D-routing-15](https://github.com/Mitronomik/IPVP/blob/ff944b137cfcc39bf9d7c4322ac0c07e2461a6aa/development/D-routing-15-20261230/REPLAY.md)
- [D-temporal-15](https://github.com/Mitronomik/IPVP/blob/13469152fcfae8b69c71a399107d4b1bd2010a3d/development/D-temporal-15-20261230/REPLAY.md)
- [B-depth-15](https://github.com/Mitronomik/IPVP/blob/467275da11bd2b70596343f3f722b9ff830b0503/cycles/B-depth-15-20261230/REPLAY.md)
