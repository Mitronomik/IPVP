# Воспроизведение D-routing-21

[Вывод](README.md) · [Протокол](PROTOCOL.md) · [Уточнение до запуска](NOTE.md) · [Этап H21](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-21)

Начать из корня IPVP в ветке ipvp-d-routing-20261229. Нужны объекты Git веток main и ipvp-d-life-20261229. Проверка сохранённых траекторий использует Python, NumPy и SciPy. Не отключать assert. Окружение при запуске — Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3.

```sh
set -e
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
echo "$tmp"
git show origin/main:parallel/20261230/round-21/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H21']
print(life['results']+':'+life['folder']+'/results')
PY
)
for k in test confirm models
do
    git show "$src/$k.npz" > "$tmp/$k.npz"
done
cd development/D-routing-21-20261230
python3 -B -m unittest -v
python3 -B route21.py "$tmp" "$tmp/repeat"
python3 -B audit21.py "$tmp" results
python3 -B audit21.py "$tmp" "$tmp/repeat"
python3 -B export21.py "$tmp" "$tmp/repeat" "$tmp/tables"
python3 -B timing21.py "$tmp" | cmp - timing.json
cmp results/summary.json "$tmp/repeat/summary.json"
python3 -B - "$tmp" <<'PY'
import sys,gzip,numpy as np
from pathlib import Path
root = Path(sys.argv[1])
with np.load('results/paired.npz',allow_pickle=False) as a,np.load(root/'repeat/paired.npz',allow_pickle=False) as b:
    assert sorted(a.files)==sorted(b.files)
    for k in a.files:
        np.testing.assert_array_equal(a[k],b[k],strict=True)
    print(len(a.files),'arrays matched')
for path in Path('tables').iterdir():
    old,new = path.read_bytes(),(root/path).read_bytes()
    if path.suffix=='.gz':
        old,new = gzip.decompress(old),gzip.decompress(new)
    assert old==new
    print(path.name,'matched')
PY
```

[route21.py](route21.py) рассчитывает заранее заданные критерии и отказывается перезаписывать каталог. [audit21.py](audit21.py) независимо проверяет статистику, сохранение действующей коррекции, расписания и цены. Для этого расчёта учитывается последнее принятое действие на каждом префиксе траектории. Аудит вызывает [replay21.py](replay21.py) для дополнительной проверки работы контроллера. Из массива экзаменационных входов и конечных весов восстанавливаются 21 входной признак, 24 скрытые активации, четыре оценки разностей и один нулевой ориентир, ограничения бюджета и решения в каждой из 13 траекторий. Применяется отдельная реализация расчёта, без импорта исходного контроллера. Входные рекомендации и потенциальные измерения берутся из архива Life, сама физика здесь повторно не моделируется. Для новой генерации и обучения см. [общее воспроизведение](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-21/REPLAY.md).

## Данные

[Сводка](results/summary.json) хранит оценки в единицах J. Префиксы test_ и confirm_ в [парных наблюдениях](results/paired.npz) соответствуют панелям. Поле line_J содержит по 13 итогов каждой линии в порядке modes из JSON. В gain_line 12 разностей относительно full по тому же списку без первого элемента. В contributions последняя ось — MSE, цена пробы, плата за смену исправления. Величины положительны при преимуществе full. Остальные поля относятся к каждой комбинации «линия, мир, такт», кроме seeds и freq. Последнее — количества решений по видам в каждой жизни. Поле fixed даёт J для трёх постоянных видов при сохранении оплаченных моментов и **буквальном** повторе всех бесплатных решений. В type_* заново вычисляется выбор на бесплатных тактах.

[Выгрузка](export21.py) записывает две таблицы отдельных решений [test](tables/test.csv.gz) и [confirm](tables/confirm.csv.gz), а также [данные каждой жизни](tables/lives.csv) и [итоги серий по мирам](tables/series.csv). Каждая запись индексируется панелью, серией, линией, миром и моментом. В lives указатель на последний оплаченный такт last_paid равен −1, если оплат не было. Цены проб в series суммарные для группы, а J средняя. В lives и series столбцы J_self, J_reverse и J_quiet описывают три варианта fixed.

- HLH, HLL и HHH — режимы с восстановлением, без восстановления и без снижения надёжности. Момент t нумеруется с нуля. При t = 0 cue равен −1, honest имеет техническое нулевое значение. Коды причины и рекомендации 0, 1, 2 означают внутренний сбой, канал команд и внешний сдвиг.
- q — выбранный маршрут с номером из [протокола](PROTOCOL.md). slots_before — число доступных проб на входе. previous и action — номер действующей коррекции до и после шага. Коды 0, 1…6, 7 и 8 означают отсутствие коррекции, восстановление нейрона с номером на единицу меньше, исправление канала команд и сдвиг прогноза по текущему сигналу.
- free_q — бесплатная альтернатива с меньшей предсказанной потерей. gain_now — фактическая J этой альтернативы минус J выбранного действия на текущем шаге. changed_correction означает отличие от коррекции при free_q, missed отмечает упущенную возможность купить полезную проверку при доступном бюджете. best_now — лучший доступный способ задним числом. regret_now — разность J выбранного и лучшего доступного решения. Эта оценка использует в том числе некупленные исходы и недоступна во время действия.

[Временной разрез](timing.json) сформирован [timing21.py](timing21.py) после просмотра основных результатов. before_b содержит число жизней с полностью израсходованным до шага b запасом по порядку HLH, HLL, HHH. Оценка исчерпания бюджета дана с нулевой нумерацией тактов.
