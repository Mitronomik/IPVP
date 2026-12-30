# Воспроизведение Life-H15

[Результаты](README.md) · [Основной протокол](PROTOCOL.md) · [Дополнительный план](MATCHED.md) · [Повтор всех веток](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-15/REPLAY.md)

Запуск из imports/life-h15/20261230, ветка ipvp-d-life-20261229. Сохраните соседние imports/life-02/20261229 с исходными весами и imports/life-h14/20261230 с загрузчиком. Проверено на Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, macOS arm64. На других платформах округление может отличаться. Проверки Python должны быть включены.

```sh
set -e
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v test_life15.py
python3 -B check_states.py results
python3 -B audit15.py results
python3 -B audit_matched.py matched
tmp=$(mktemp -d)
echo "$tmp"
python3 -B life15.py "$tmp/results"
python3 -B matched15.py "$tmp/matched"
python3 -B - "$tmp" <<'PY'
from pathlib import Path
import numpy as np
import sys
for name in ('results','matched'):
    original = Path(name)
    repeat = Path(sys.argv[1])/name
    assert {f.name for f in original.iterdir()}=={f.name for f in repeat.iterdir()}
    for f in original.iterdir():
        q = repeat/f.name
        if f.suffix=='.npz':
            with np.load(f,allow_pickle=False) as a,np.load(q,allow_pickle=False) as b:
                assert a.files==b.files
                for k in a.files:
                    np.testing.assert_array_equal(a[k],b[k],strict=True)
        else:
            assert f.read_bytes()==q.read_bytes()
    print(name,'OK')
PY
```

[Аудит состояний](check_states.py) использует D0 для симуляции, начальной сети и шага градиента. Расширение и прямой проход проверены отдельно. Восстанавливаются все шаги экзамена основного опыта. [Аудитор основного селектора](audit15.py) независимо подгоняет выход через расширенный МНК, проверяет решения и всю сводку. [Дополнительный аудит](audit_matched.py) отдельно пересчитывает ошибки последнего поколения из весов, тарифы, подгонки и сравнения. Код [разбивки по ситуациям](decompose.py) пишет CSV и JSON в свой каталог. Для отдельной копии после предыдущих команд можно выполнить следующее.

```sh
cp decompose.py "$tmp/"
python3 -B "$tmp/decompose.py"
diff -u matched_cases.csv "$tmp/matched_cases.csv"
diff -u decomposition.json "$tmp/decomposition.json"
```

## Форматы

- В [results](results/) файлы calibration.npz, train.npz и test.npz содержат seeds (разогрев, линия, продолжение), x (14 признаков), invariance, current, old, mac, steps, width. Оси журнала — линия, пять сценариев из протокола, четыре действия, шесть поколений. В mac уже включена оплата данных. Резерв 10 000 учитывается один раз при расчёте потери в первом поколении. В test.npz поля extra_* соответствуют трём альтернативам с дополнительным обучением.
- В архивах с суффиксом номера линии source_weights задаёт исходную сеть, snapshots — пять состояний на границе решения, weights — сценарий, действие, поколение и плоские веса. Для обучения и калибровки сохранены последние веса, на экзамене все шесть шагов по поколениям для семи вариантов. Порядок тензоров A, B, C, b, c как в D0 с дополнением нулями до длины 332. Длина задаётся шириной n как n² + 7n + 2. В models.npz записаны параметры четырёх регрессий и индекс лучшего постоянного действия. В decisions.npz лежат прогнозы и принятые решения.
- В [matched](matched/) первые четыре действия как в основном опыте. Последние три — дополнительные шаги обучения, памяти, нового опыта. Массивы *_weights_XX.npz хранят по шесть линий с первой позицией XX. Для каждой записан исходный вектор, затем по каждому из пяти сценариев снимок после префикса и семь финальных сетей. Параметры в fit.npz, прогнозы и решения в decisions.npz.
- В [таблице](matched_cases.csv) для нового экзамена 360 строк. Код выбора 0 означает дополнительные шаги обучения, 1 память, 2 дополнительный опыт, 3 рост. prior и adjusted обозначают контроллеры со старыми и новыми целями, restricted отключает рост у второго. best использует ответы оценщика. grow_gain и grow_tail сравнивают рост с лучшим вариантом фиксированной ширины на всём отрезке и на его второй половине. improve и increment — выигрыши над первым контроллером и над собственным запретом роста.

[Опись](SHA256SUMS) · [Журнал основного запуска](run.log) · [Повтор дополнительного](paired-repeat.log).
