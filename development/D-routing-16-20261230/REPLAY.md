# D-routing-16 · Воспроизведение

[Итоги](README.md) · [Протокол](PROTOCOL.md) · [Исходный код](route16.py) · [Опись](SHA256SUMS)

Среда запуска — Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, macOS arm64. Обычный режим Python с включёнными проверками. Программе нужны только [два входа Life-H16](https://github.com/Mitronomik/IPVP/tree/ipvp-d-life-20261229/imports/life-h16/20261230/results). Архивы весов родительских рекуррентных сетей остаются в ветке Life.

Запустите из каталога `development/D-routing-16-20261230` в полном клоне IPVP c доступными объектами `origin/main` и `origin/ipvp-d-life-20261229`. Для новой публикации обновите ссылки через `git fetch origin`. Путь и идентификатор ревизии Life берутся из [описи раунда](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-16/studies.json). Выход пишется во временный каталог.

```sh
set -e
export KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=$(mktemp -d)
echo "$base"
git show origin/main:parallel/20261230/round-16/studies.json > "$base/studies.json"
python3 -B - "$base" <<'PY'
import json,sys,subprocess
from pathlib import Path
root = Path(sys.argv[1])
life, = [v for v in json.loads((root/'studies.json').read_text()) if v['id']=='Life-H16']
for part in ('train.npz','test.npz'):
    obj = life['results']+':'+life['folder']+'/results/'+part
    (root/part).write_bytes(subprocess.check_output(['git','show',obj]))
PY
python3 -B -m unittest -v test_route16.py
python3 -B audit16.py "$base" results
python3 -B decompose16.py results > "$base/diagnostic.json"
diff -u diagnostic.json "$base/diagnostic.json"
python3 -B route16.py "$base" "$base/repeat"
python3 -B - "$base/repeat" <<'PY'
from pathlib import Path
import sys
import numpy as np
old,new = Path('results'), Path(sys.argv[1])
assert {p.name for p in old.iterdir()}=={p.name for p in new.iterdir()}
for path in sorted(old.iterdir()):
    twin = new/path.name
    if path.suffix=='.npz':
        with np.load(path,allow_pickle=False) as a,np.load(twin,allow_pickle=False) as b:
            assert set(a.files)==set(b.files)
            for name in a.files:
                np.testing.assert_array_equal(a[name],b[name],strict=True)
            print(path.name,len(a.files),'arrays matched exactly')
    else:
        assert path.read_bytes()==twin.read_bytes()
        print(path.name,'matched byte for byte')
print('PASS')
PY
```

[Синтетические проверки](tests.log) включают удаление сигналов и исходов перед фиксацией запросов, затем удаление исходов перед выбором действия. [Независимый расчёт](audit16.py) сверяет источники, тройки пар с совпадающими префиксами, цены, число шагов и полное содержание файлов. Четыре сети восстанавливаются решением дополненной прямоугольной системы методом наименьших квадратов. Ожидания по перестановкам получены перебором всех различных назначений в каждой линии. Использован парный анализ по 96 линиям с `scipy.stats.ttest_1samp` и двумя поправками Холма. Целые решения проверяются точно, вещественные показатели с абсолютным допуском 10⁻¹⁰. Сверка повторного запуска в конце команд строже. При другой реализации линейной алгебры возможны различия округления.

## Что сохранено

- [fit.npz](results/fit.npz) хранит `train_ids` в порядке исходное семя, номер линии и семя продолжения. Ключи `m0`…`m3` с уточнениями `center`, `scale`, `hidden`, `coeff` и `bias` задают четыре сети D, A, T и выбора проверки. `train_scores` содержит прогнозы F−G на второй половине разработки. `router_targets` — фактические выигрыши A и T относительно D на тех же линиях.
- [requests.npz](results/requests.npz) записан до чтения платных сигналов на экзамене. В нём `test_ids`, прогнозы `gains` для A и T и массив `order` размера 6×96×8. Оси задают политику (свободная, DA, DT, D, A, T), линию и сценарий. Коды запросов 0, 1, 2 означают D, A, T.
- [actions.npz](results/actions.npz) записан до чтения экзаменационных ошибок. Прогноз `pred` и возможное действие `potential` имеют размер 96×8×3. Итоговое действие `decision` повторяет размер `order`. Коды 0 и 1 означают F и G.
- [costs.npz](results/costs.npz) содержит средние за шесть поколений текущую и старую ошибки, расход MAC и итоговую потерю по осям линии, сценария, запроса и действия. В `fees` только плата за запрос. Она уже включена в MAC первого поколения.
- [summary.json](results/summary.json) содержит результаты проверок, включая по 96 парных значений для каждого сравнения. [Дополнительный разбор](decompose16.py) создаёт [diagnostic.json](diagnostic.json) по тем же архивам. Порядок в `chosen` и `gain_vs_always` — D, A, T, в `winner` четвёртая ячейка учитывает зазор до 10⁻⁸. Поля `regime_gain` и `action_gain` разбивают выигрыш относительно D на эффект смены режима вычислений с тем же окончательным действием и эффект замены действия внутри оплаченного режима. В `components` та же разность представлена через взвешенные составляющие потери. В `twins` хранятся числа пар с разными строгими победителями и случаи расхождения итоговых действий в порядке D, A, T. Разбор описательный, без дополнительных статистических выводов.
