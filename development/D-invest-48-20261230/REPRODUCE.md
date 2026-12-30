# D-invest-48 · Воспроизводимость

Ветка ipvp-d-recheck-20261228, папка development/D-invest-48-20261230. CPython 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8. CPU, включённые assert, один поток BLAS. Ни GPU, ни внешние данные не нужны. Запуск из каталога опыта. Скрипты первичного расчёта не перезаписывают файлы данных.

## Проверка готовых результатов

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 tools/verify.py
sha256sum -c D47.sha256
sha256sum -c LOCK.sha256
sha256sum -c TRAIN.sha256
python3 -Werror checks.py
python3 -Werror audit_train.py
python3 -Werror audit.py
bash recheck.sh
```

audit_train.py проверяет записанные решения и восстанавливает траекторию обновлений по ним. Для побайтовой проверки он использует также те же функции вычисления признаков и выхода, что и при обучении. audit.py отдельно реализует переходы GRU через tanh, считает шансы в логарифмах и проверяет решения по сохранённым лентам. recheck.sh в чистом каталоге сравнивает вычисленные CSV и решение с оригиналами. Для сопоставления унаследованных файлов с соседним D47 можно выполнить следующую команду.

```bash
(cd ../D-invest-47-20261230 && sha256sum -c ../D-invest-48-20261230/D47.sha256)
```

## Воспроизведение с исходными весами

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD"
dst=$(mktemp -d)
cp *.py *.sha256 PROTOCOL.md "$dst/"
cd "$dst"
mkdir raw results tools
cp "$base/tools/verify.py" tools/
cp "$base"/raw/{weights,readers,fit*}.npz raw/
python3 -Werror checks.py
python3 -Werror model.py
sha256sum -c TRAIN.sha256
python3 -Werror evaluate.py
python3 -Werror score.py
python3 -Werror describe.py
python3 -Werror audit_train.py
python3 -Werror audit.py
python3 plot.py
for f in "$base"/raw/*.npz "$base"/results/*.csv "$base"/results/decision.json; do
    cmp "${f#"$base"/}" "$f"
done
echo "$dst"
```

Побайтовое совпадение предполагает совместимый процессор, BLAS и упаковку ZIP. Вид рисунка зависит от шрифта. Данные и журнал первой описательной сводки в diagnostics не входят в воспроизведение.

## Словарь

- D47.sha256 закрепляет четыре типа унаследованных объектов — core.py, tools/verify.py, исходные читатели и параметры контроллеров с обоими выходами. LOCK.sha256 включает код обучения, теста и решения и план. TRAIN.sha256 закрепляет все новые параметры и обучающие истории. SHA256SUMS охватывает все файлы, кроме самого перечня.
- Все архивы NPZ читаются с allow_pickle=False. Биты нумеруются с нуля от младшего. Шаги в CSV от 1, позиции массивов от 0. Операции F=0, I=1. Адрес равен XOR операции с указателем. Для Slot и Rel код рекомендаций в журнале уже приведён к операциям. На вход G рекомендации идут в исходном интерфейсе.
- raw/train.npz хранит env с осями блок, шаг, эпизод. Биты 0–3 дают указатель, правильную операцию, случайный успех и тип мира. Исходная лента однозначно задана core.tape и семенами из плана. В G скрытые переменные среды не передаются. Доступны только текущие признаки и результаты выполненных действий.
- raw/router*.npz содержит code с осями блок, вариант G/Y, шаг, эпизод. Биты 0–3 дают советы O, H, выбор H и успех. Позиции path — начальная и затем каждые 8 обновлений по два вектора длины 321. Первый слой записан построчно, затем смещения, веса и смещение последнего слоя. digest хранит SHA256 двух векторов после каждого блока. m и v — финальные моменты Adam. В stats идут средняя выплата, доля H, доля расхождений, средняя вероятность H и норма градиента.
- raw/tapes0,3,6,9.npz содержат по три новых общих блока начиная со смещения 0,3,6,9 от 4001. В raw/exam*.npz массив game с осями блок, шаг, политика O/H/G/Y/R/S/W/P, мир F/I/noise/FI/IF, эпизод. Код как в обучении. В forced и native оси блок, шаг, мир F/I, эпизод. Биты 0–5 дают рекомендации O, H, выбор H у G, выбор H у Y, фактическую операцию для продолжения истории и её успех.
- В results первичные таблицы из score.py — evidence, games, blocks, curves, returns, criteria и decision.json. В evidence поля G_true и G_false означают поддержку рекомендации, совпадающей со свидетельствами, когда те верны или обманчивы. В returns rateA относится к выбору альтернативы при любой истине. Пустая доля означает отсутствие случаев. В blocks поле hit даёт число правильных адресов из 3072 в одном мире. В curves один шаг по всем основам.
- После основного решения describe.py добавляет summary, training, usage, return_counts и differences. В summary первые две колонки идентифицируют группу и правило. Все значения долей даны на шкале 0–1. В usage сравнение с W и H относится к их собственным траекториям. В differences блок равновесно объединяет два стабильных мира. plot.py формирует overview.png.
