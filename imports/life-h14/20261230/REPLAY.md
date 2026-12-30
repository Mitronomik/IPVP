# Воспроизведение Life-H14

Рабочий каталог — эта папка ветки ipvp-d-life-20261229. В репозитории рядом нужны imports/life-02/20261229 и все файлы его описи. Исходная версия Life 0.2 закреплена по SHA-256 в [life14.py](life14.py). Для совместного запуска с тремя остальными ветками см. [инструкции этапа](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-14/REPLAY.md).

Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3. Не включайте оптимизацию Python, она отключает проверки. Запись производится в новый временный каталог.

```sh
set -e
export KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tmp=$(mktemp -d)
echo "$tmp"
shasum -a 256 -c SHA256SUMS
(cd results && shasum -a 256 -c ../FIRST.sha256)
python3 -B -m unittest -v test_life14.py
python3 -B audit14.py results
python3 -B life14.py "$tmp/primary" > "$tmp/main.log"
python3 -B sensitivity.py > "$tmp/sensitivity.json"
diff -u sensitivity.json "$tmp/sensitivity.json"
python3 -B paired14.py "$tmp/paired" > "$tmp/paired.log"
python3 -B - "$tmp" <<'PY'
from pathlib import Path
import numpy as np
import sys
for name,out in [('results','primary'),('paired','paired')]:
    a = Path(name)
    b = Path(sys.argv[1])/out
    assert {p.name for p in a.iterdir()}=={p.name for p in b.iterdir()}
    for p in a.iterdir():
        q = b/p.name
        if p.suffix=='.npz':
            with np.load(p,allow_pickle=False) as x,np.load(q,allow_pickle=False) as y:
                assert sorted(x.files)==sorted(y.files)
                for k in x.files:
                    np.testing.assert_array_equal(x[k],y[k],strict=True)
        else:
            assert p.read_bytes()==q.read_bytes()
    print(name,'OK')
PY
```

[Аудитор](audit14.py) независимо восстанавливает обучение селектора и переходы по данным D0. Для среды, градиента и операции роста взят тот же исходный D0. [Чувствительность](sensitivity.py) и [дополнительное сравнение](paired14.py) читают закреплённые исходные results. Первые две цены в чувствительности — бесплатные вычисления и исходная цена. Третья — двойная. Повторный запуск с другими библиотеками линейной алгебры может дать иное округление.

## Форматы

- [Сводка](results/summary.json) содержит порядок режимов и столбцов, цену, проверки и счётчики. [Строки](results/lines.csv) содержат парные сравнения по каждой линии.
- В results/fork_S_LL.npz поля ids, k, records и weights задают исходные семена с номером линии, длину общего участка, числовой журнал и снимки сети. Первые оси records идут по двум законам продолжения, пяти политикам и 20 поколениям. В weights сохранён также старт. Массив controller.npz содержит параметры селектора и данные подгонки. Формы определены [кодом опыта](life14.py).
- В paired/pairedS.npz массивы originalL содержат из одного состояния два варианта продолжения на исходном потоке. Массивы extraL имеют оси нового потока, закона, политики, поколения и столбца. Длины зависят от K. [Имена полей и агрегаты](paired/summary.json) · [Журнал повтора](paired-repeat.log).
- [Первоначальная опись](FIRST.sha256), [первый журнал](first-run.log) и [сверка](first-match.log) относятся к полному запуску при пропущенном флаге --smoke. [Хронология](README.md) сохраняет это отклонение.
