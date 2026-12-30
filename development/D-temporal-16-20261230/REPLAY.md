# D-temporal-16 · Повторение и проверка

[Вывод](README.md) · [Протокол](PROTOCOL.md) · [Общий опыт](https://github.com/Mitronomik/IPVP/tree/main/parallel/20261230/round-16) · [Контрольные суммы](SHA256SUMS)

## Повтор в отдельном каталоге

Запуск из корня полного клона IPVP на ветке `ipvp-d-temporal-20261229`. Для доступа к первичным данным Life-H16 и общему указателю при необходимости выполните `git fetch origin main ipvp-d-life-20261229`. Версию первичных данных выбираем по записи Life-H16 в [studies.json](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-16/studies.json). Хеши двух исходных архивов сохранены в [summary.json](results/summary.json). Восстановление самой среды описано в [общем руководстве](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-16/REPLAY.md).

Исходное окружение macOS arm64, Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3. Оптимизацию Python отключить. Для первоначального повтора использовались локальные копии тех же входных файлов. Сравнение на совпадение всех элементов относится к той же среде. На другой платформе может отличаться округление в линейной алгебре.

```sh
set -e
export KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tmp=$(mktemp -d)
echo "$tmp"
git show origin/main:parallel/20261230/round-16/studies.json > "$tmp/studies.json"
src=$(python3 -B - "$tmp/studies.json" <<'PY'
import json,sys
life, = [d for d in json.load(open(sys.argv[1])) if d['id']=='Life-H16']
print(life['results']+':'+life['folder']+'/results')
PY
)
for name in train test
do
    git show "$src/$name.npz" > "$tmp/$name.npz"
done
cd development/D-temporal-16-20261230
LC_ALL=C shasum -a 256 -c SHA256SUMS
python3 -B -m unittest -v test_time16.py
python3 -B audit16.py "$tmp" results
python3 -B time16.py "$tmp" "$tmp/repeat"
python3 -B audit16.py "$tmp" "$tmp/repeat"
python3 -B diagnostic16.py "$tmp" "$tmp/repeat" "$tmp/check"
diff -u cases.csv "$tmp/check/cases.csv"
diff -u diagnostic.json "$tmp/check/diagnostic.json"
diff -u results/summary.json "$tmp/repeat/summary.json"
python3 -B - "$tmp/repeat" <<'PY'
from pathlib import Path
import sys
import numpy as np
root = Path(sys.argv[1])
orig = Path('results')
assert {f.name for f in orig.iterdir()}=={f.name for f in root.iterdir()}
for path in sorted(orig.glob('*.npz')):
    with np.load(path,allow_pickle=False) as a,np.load(root/path.name,allow_pickle=False) as b:
        assert set(a.files)==set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key],b[key],strict=True)
        print(path.name,len(a.files),'arrays matched exactly')
print('Summary, diagnostic report and cases.csv matched exactly')
PY
```

[Независимая проверка](audit16.py) без импорта исходного расчёта воспроизводит все 14 обучений через расширенный метод наименьших квадратов со штрафом на веса. Программа эксперимента использует нормальные уравнения. Аудитор заново вычисляет метки на отложенных сериях, проверяет оптимальность порога, два платёжных плана, все запросы, действия, потери и статистические решения. Дискретные решения должны совпасть в точности. Численный допуск для прогнозов и сводки равен 10⁻¹⁰. Состояния физической модели проверяются отдельно в Life-H16.

## Форматы

Сценарии идут в порядке 000→0, 010→0, 100→0, 001→1, 111→1, 111→0, 010→1, 100→1. Всюду 0 в поле действия означает прежнюю ширину F, 1 означает расширение G. Запрос кодируется отдельно. Методы по порядку — ordered, unordered, last, rule, swap, direct, always, blind, exchange.

- [fit.npz](results/fit.npz) хранит идентификаторы 192 обучающих линий, параметры 14 сетей и промежуточные расчёты. У каждой сети mu и sd задают стандартизацию, w и b задают скрытый слой, coef и bias задают выход. fold0…fold3 обозначают исключённую серию, суффикс 0 указывает на direct и 1 на tested. out_of_fold содержит их прогнозы для исключённых серий с осями «линия, сценарий, сеть». gain равен фактической разности потерь direct минус tested на этих сериях. rule хранит порог и два решения слева и справа от него. Значение −1 кодирует постоянное правило.
- [orders.npz](results/orders.npz) фиксирует идентификаторы 96 экзаменационных линий, запросы stage (0 или 1) по осям «линия, сценарий, метод» и прогнозы чистого выигрыша scores для первых трёх методов. Этот файл записан до чтения испытательных проб.
- [decisions.npz](results/decisions.npz) хранит прогнозы raw в порядке direct, tested, blind и итоговые действия action для всех девяти методов. Файл записан до чтения экзаменационных потерь.
- [loss.npz](results/loss.npz) содержит средние за шесть поколений потери по осям «линия, сценарий, метод». В [summary.json](results/summary.json) находятся проверки main и controls, признаки зачёта primary и practical, защита старого навыка guard, счётчики coverage и twins, средние по политикам policies и хеши входов inputs.
- [cases.csv](cases.csv) и [diagnostic.json](diagnostic.json) созданы [после основного расчёта](diagnostic16.py). Каждая строка CSV описывает один сценарий Ordered. source, line и stream указывают линию. forecast и asked дают прогноз пользы и запрос. trial_mac указывает цену доступной пробы даже при отказе. direct и after_trial дают выбор без пробы и с обязательной пробой, final фиксирует реальное действие селектора. best_direct и best_paid обозначают лучшие действия на двух бюджетах. Потери соответствующих решений селектора хранятся в loss_direct, loss_after_trial и loss_final. gain_if_requested равен разности первых двух. В диагностике beneficial и harmful считают разности выше 10⁻⁵ и ниже −10⁻⁵. corrected и damaged считают пересмотры по лучшему действию на уже оплаченном бюджете. Вклад расходов и вклад смены решения усреднены по всем строкам раздела.
- Журналы сохранили [первый запуск](run.log), [15 тестов](tests.log), [аудит](audit.log) и [повтор](replay.log).
