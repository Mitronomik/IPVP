# Воспроизведение D-temporal-17

[Результат](README.md) · [Протокол](PROTOCOL.md) · [Сводка этапа и все исследования](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-17)

Проверено на Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, macOS arm64. Оставить проверки assert включёнными. Нужна ветка ipvp-d-temporal-20261229 и объекты Git веток main, ipvp-d-life-20261229. При необходимости выполните `git fetch origin main ipvp-d-life-20261229`. Начальная папка — корень IPVP в ветке ipvp-d-temporal-20261229.

```sh
set -e
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tmp=$(mktemp -d)
echo "$tmp"
git show origin/main:parallel/20261230/round-17/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H17']
print(life['results']+':'+life['folder']+'/results/test.npz')
PY
)
git show "$src" > "$tmp/test.npz"
cd development/D-temporal-17-20261230
shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v test_time17.py
python3 -B audit17.py "$tmp" results
python3 -B time17.py "$tmp" "$tmp/repeat"
python3 -B audit17.py "$tmp" "$tmp/repeat"
python3 -B diagnostic17.py "$tmp" "$tmp/repeat" "$tmp/check"
cmp cases.csv "$tmp/check/cases.csv"
cmp diagnostic.json "$tmp/check/diagnostic.json"
cmp results/summary.json "$tmp/repeat/summary.json"
python3 -B - "$tmp/repeat" <<'PY'
from pathlib import Path
import sys
import numpy as np
root = Path(sys.argv[1])
orig = Path('results')
assert {f.name for f in orig.iterdir()}=={f.name for f in root.iterdir()}
with np.load(orig/'paired.npz',allow_pickle=False) as a,np.load(root/'paired.npz',allow_pickle=False) as b:
    assert set(a.files)==set(b.files)
    for key in a.files:
        np.testing.assert_array_equal(a[key],b[key],strict=True)
    print(len(a.files),'arrays matched exactly')
print('Summary, diagnostic report and cases.csv matched exactly')
PY
```

[Независимый пересчёт](audit17.py) не импортирует исходный анализ. Для 128 линий он восстанавливает сочетания пауз и переходов из хронологических записей. Сверяет доступность действий, их соответствие оценкам контроллера и предписанным правилам, целостность записей, сдвиг ответов, фактическое число обновлений и оплату каждого шага. Повторно считает обе семьи парных тестов и сверяет поля сводки. Для массивов требуется точное совпадение, для вещественных значений в сводке применяются абсолютный допуск 10⁻¹² и относительный 10⁻¹⁰. Обучение, адресация по скрытым признакам и состояния сетей проверяются отдельно в Life-H17.

## Что сохранено

- [paired.npz](results/paired.npz) читается с allow_pickle=False. ids — семя серии и номер линии. В slot хранятся исходные номера четырёх последующих развилок (1…4), в law действующий на каждой закон. Четыре столбца упорядочены как короткая пауза без смены, короткая со сменой, длинная без смены, длинная со сменой. loss — потери по осям «линия, сочетание, политика» для Full, Blank, Shuffle, Direct и Fixed. gain — средняя парная разность «контроль минус Full» по осям «линия, пауза, контроль» в том же порядке без Full.
- [summary.json](results/summary.json) содержит признаки зачёта primary и practical, семейства сравнений main и controls, наблюдаемое покрытие coverage, сохранение прежнего навыка guard, потери с разбивкой по сочетаниям panels, изменение преимущества long_minus_short и SHA-256 исходных данных inputs. Числа положительных и отрицательных линий вычисляются по знаку разности без пороговой зоны.
- [cases.csv](cases.csv) и [diagnostic.json](diagnostic.json) создаёт [отдельный расчёт](diagnostic17.py). Журнал хранит по одной строке на свободную развилку в порядке исполнения. Показаны режимы мира и длина паузы. read_at — номер считанной записи Full, ноль соответствует первой обязательной развилке. read_age — сколько развилок прошло с момента записи, read_gap_updates — сколько промежуточных обновлений между записью и чтением. read_trial и read_same_law отмечают запись, возникшую после T, и совпадение закона тогда и сейчас. Если чтения не было, соответствующие поля пусты. write, width и final_width относятся к Full. shuffle_key и shuffle_value — номера выбранного ключа и источника ответа, −1 при пустой памяти. Для каждого режима приведены запрос arm, итоговый выбор action, полная плата mac и потеря loss.
- В диагностике age содержит числа прочитанных записей возраста 1, 2, 3 и 4 развилки. Слагаемые current, old и expense приведены с весами в функции потерь и в сумме дают total. Сравнения same и change разделяют отсутствие и наличие смены закона. Различия в решениях после расходящихся траекторий не показывают эффект одного изолированного обращения к памяти.

[Первый запуск](run.log) · [Тесты](tests.log) · [Аудит](audit.log) · [Повтор](replay.log) · [Опись](SHA256SUMS)
