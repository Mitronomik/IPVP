# D-invest-49 · Воспроизводимость

Ветка ipvp-d-recheck-20261228, папка development/D-invest-49-20261230. CPython 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8. CPU, включённые assert, по одному потоку BLAS. Ни GPU, ни внешние данные не нужны. Команды выполнять в каталоге опыта. Скрипты первичного расчёта отказываются перезаписывать существующие массивы и таблицы.

## Сверка готового результата

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 tools/verify.py
sha256sum -c D48.sha256
sha256sum -c LOCK.sha256
sha256sum -c TRAIN.sha256
sha256sum -c SCORE.sha256
python3 -Werror checks.py
python3 -Werror audit_train.py
python3 -Werror audit.py
bash recheck.sh
```

audit_train.py проверяет обновления по сохранённым действиям, использует некоторые общие функции чтения и расчёта признаков. audit.py вычисляет тестовые решения через отдельную реализацию GRU, восстанавливает предложения и результаты, считает логарифмы шансов и сверяет критерии. recheck.sh пересобирает CSV и JSON в чистой временной папке. Для сравнения унаследованных файлов с соседним D48 при его наличии можно выполнить следующую команду.

```bash
(cd ../D-invest-48-20261230 && sha256sum -c ../D-invest-49-20261230/D48.sha256)
```

## Воспроизведение с исходными операндами

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD"
dst=$(mktemp -d)
cp *.py *.sha256 PROTOCOL.md "$dst/"
cd "$dst"
mkdir raw results tools
cp "$base/tools/verify.py" tools/
cp "$base"/raw/{weights,readers,fit*,train,router*}.npz raw/
python3 -Werror checks.py
python3 -Werror train49.py
sha256sum -c TRAIN.sha256
python3 -Werror test49.py
python3 -Werror score49.py
python3 -Werror summary.py
python3 -Werror audit_train.py
python3 -Werror audit.py
python3 plot.py
for f in "$base"/raw/*.npz "$base"/results/*.csv "$base"/results/decision.json; do
    cmp "${f#"$base"/}" "$f"
done
echo "$dst"
```

Байтовая идентичность зависит от платформы, BLAS и упаковки ZIP. Рисунок зависит от шрифтов. model.py и evaluate.py сохранены из D48 как модули. Их собственные исполняемые точки входа не используются.

## Словарь

- D48.sha256 связывает исходные файлы D48. LOCK.sha256 связывает протокол, код обучения и генерации теста, исходные операнды и предварительные проверки. TRAIN.sha256 закрепляет новые параметры, траектории и перестановки. SCORE.sha256 фиксирует оценивание и проверку обучения. SHA256SUMS описывает все файлы кроме самого списка.
- Все массивы NPZ читаются с allow_pickle=False. Биты нумеруются от младшего с 0. Операции F=0 и I=1. Физический адрес равен XOR операции с битом указателя. Показ O,H кодируется 0, показ H,O кодируется 1. Выбор H в журнале равен XOR выбора второй позиции и бита перестановки. В отчёте шаги с 1.
- Для унаследованных raw/train, raw/weights, raw/readers, raw/fit*, raw/router* см. [формат D48](../D-invest-48-20261230/REPRODUCE.md). Параметры G,Y извлекаются из последней записи path. Исходная GRU берётся из weights, выход H из new архива fit.
- В raw/order.npz биты показа расположены по блоку, шагу и эпизоду. В raw/mix*.npz оси code — блок, X/Z, шаг, эпизод. Биты 0–3 дают предложения O,H в операциях, выбор H и успех. path содержит нулевую точку и пары 321-мерных векторов через каждые 8 обновлений. После каждого блока digest содержит SHA256 пары. m,v — последние моменты Adam. В stats идут выплата, доля H, доля разногласий, средняя вероятность второй позиции и норма градиента.
- В raw/held0,3,6,9 по три общих тестовых блока со смещением от 5001. shift — тестовые перестановки, forced — действия для общих историй, random — выбор H для R. В raw/exam*.npz оси game — блок, шаг, политика O/H/G0/G1/Gr/X0/X1/Xr/Yr/Zr/R/S/W/P, мир F/I/noise/FI/IF, эпизод. Код как в обучении. shadow — выбор H при обращении показа для Xr на его фактическом состоянии, без оси политики.
- В тех же exam поля rec и old — общие заданные истории и истории O. Оси блок, шаг, мир F/I, эпизод. Биты 0–3 дают советы O, H, операцию продолжения, успех. В bits и oldbits по 2 бита на каждый из G,Y,X,Z от младшего к старшему, внутри пары выбор H при прямом и обратном порядке. В keys и oldkeys шесть троичных цифр от младшей — четыре входа GRU и два совета в исходном интерфейсе, со сдвигом на +1. В error и olderror суммы абсолютных отклонений p₀+p₁ от единицы на разногласиях по блоку, шагу, переключателю и прошлой награде −1/0/+1. Полные вероятности восстанавливаются детерминированным вычислением из параметров и историй.
- Итоги score49.py в results — paired, profile, groups, games, blocks, curves, returns, criteria, decision.json. В paired и profile flip — доля, в games flip — число смен на разногласиях Xr при теневой проверке. В returns поле rateA относится к выбору A независимо от истинного мира. В blocks и curves поле H — число выборов H при расхождении. В blocks hit — число попаданий из 3072 шагов данного блока. Пустая доля означает отсутствие знаменателя. В сводках summary.py таблица summary даёт равный вес каждому старту, matched — равный вес каждой двусторонней группе внутри сети, return_counts объединяет события, differences сравнивает Xr с каждой альтернативой на равновесной смеси F и I, training распаковывает stats. plot.py формирует overview.png.
