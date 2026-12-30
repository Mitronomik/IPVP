# Как воспроизвести H20 и H20-P

Использован Python 3.12.10 с NumPy 2.1.3, SciPy 1.15.3 и PyTorch 2.6.0 на CPU. Включите проверки assert. Для команд ниже нужен полный клон IPVP с объектами всех ветвей из [описи](studies.json). Выполняйте из корня main. Время в журналах указано в UTC. Разные библиотеки линейной алгебры могут дать отличия округления.

## Проверить архив без обучения

```sh
set -e
hub=parallel/20261230/round-20
export LC_ALL=C KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$hub/verify.py"
(cd "$hub" && python3 -B -m unittest -v)
```

[verify.py](verify.py) восстанавливает четыре директории из точных версий Git во временном каталоге. Сравнивает состав и содержимое файлов на моментах фиксации протокола, кода, первичных результатов и итогов. Для D-routing учтена версия после [поправки](DESIGN.md). У B-depth два дополнительных протокола попадают в архив до первичных результатов. Проверяются SHA-256, парные сравнения, физика движений, отложенные наблюдения, номера узлов, [сводка](summary.json) и выгрузка 3 072 решений. Проверка [H20-P](NOISE.md) заново сопоставляет адрес для каждой линии и момента, восстанавливает стоимости из тарифов и потерь, пересчитывает статистику. Доступен и режим проверки четырёх готовых директорий без обращения к истории Git.

## Повторить расчёт с нуля

Продолжение предыдущего блока. Команды создают новые каталоги и не изменяют первичные данные.

```sh
tmp=$(mktemp -d)
echo "$tmp"
git archive fa85e93c4c400d9430e13cc6090ad095afb4f806 imports/life-02/20261229 imports/life-h17/20261230 imports/life-h18/20261230 imports/life-h19/20261230 imports/life-h20/20261230 | tar -x -C "$tmp"
life="$tmp/imports/life-h20/20261230"
git archive 5c9b9a674d4a12bce1b5ab189e5279a655f7613b development/D-routing-20-20261230 | tar -x -C "$tmp"
route="$tmp/development/D-routing-20-20261230"
git archive ef6d0eef3890696ac13df63fac9439e2e1031ed4 development/D-temporal-20-20261230 | tar -x -C "$tmp"
time="$tmp/development/D-temporal-20-20261230"
git archive e5e8f93d390a824629812b123da8d050df615606 cycles/B-depth-20-20261230 | tar -x -C "$tmp"
depth="$tmp/cycles/B-depth-20-20261230"
python3 -B "$hub/verify.py" "$life" "$route" "$time" "$depth"
for study in "$life" "$route" "$time" "$depth"
do
    (cd "$study" && python3 -B -m unittest -q)
done
python3 -B "$hub/launch.py" "$life" "$route" "$time" "$depth" --output "$tmp/repeat" --workers 3
python3 -B "$hub/compare_replay.py" "$life" "$route" "$time" "$depth" "$tmp/repeat"
python3 -B "$hub/noise.py" "$life" "$tmp/noise"
python3 -B "$hub/noise_inputs.py" "$life" "$tmp/inputs"
python3 -B "$hub/equal.py" "$life" "$tmp/equal"
python3 -B - "$hub" "$tmp" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from compare_replay import compare
for folder in ('noise','inputs','equal'):
    print(folder,compare(Path(sys.argv[1])/folder,Path(sys.argv[2])/folder))
PY
```

### Что сверять

- [Запуск](run.json) использовал 4 рабочих процесса генерации Life. Далее запускались три независимых анализа параллельно. [Первая попытка повтора](retry-failed.json) остановилась в OpenMP при открытии разделяемой памяти. Сохранён [лог](retry-failed.log). Повтор с теми же тремя процессами и без изменения кода [успешен](repetition.json). [Сравнение](replay.log) подтвердило совпадение имён, типов, форм и значений всех 274 массивов, а также полное совпадение остальных файлов в results. При загрузке обучающих данных Life для diagnosis и routing начальные команды и контрольные движения вынесены из -raw в отдельные -initial и -check.
- В H20-P [первая версия](https://github.com/Mitronomik/IPVP/commit/bbefeb5393db5565669482e952aedf80fab48776) остановилась на требовании точного совпадения контрольной потери. [Восстановлен порядок операций H20](https://github.com/Mitronomik/IPVP/commit/354b8ae6f60a359e64ea30ae68b04270b00b119a) при вычислении сдвига. Максимальная ошибка округления до поправки составила 5,56 × 10⁻¹⁷.
- При проверке первого вывода H20-P обнаружено, что отбор внутренних нарушений по маске и последующее изменение формы смешивали порядок историй и моментов. [Первая таблица](superseded-wrong-order.json) оставлена исключительно для аудита и **недействительна**. [Исправление](https://github.com/Mitronomik/IPVP/commit/591e2e6af89c2354a2b8d09cff9f9dca387cd794) выбирает историю SELF отдельно в каждом такте. Первичный B-depth-20 сразу сравнивал по трём осям. [Повтор H20-P](noise-replay.log) подтвердил совпадение всех 56 массивов до и после поправки и двух исправленных запусков между собой. Вывод об адресе изменился. Оценки J, данные и исходный вердикт H20 сохранились.
- [Отдельная генерация](inputs.log) восстановила все входы H20-P в [inputs](inputs/) и сверила выходы с [noise](noise/) для точного и зашумлённого измерений. Входные архивы содержат эталонный сигнал alarm, шум eta, тарифы, исходные веса, движения и все потери при точном измерении. Для обновления прогноза при шуме используется world_loss из соответствующего выходного архива.
- [Журнал общей проверки](checks.log) включает запуск 90 тестов, аудит готовых каталогов и проверку чтения истории на временных деревьях Git из тех же файлов. Идентификаторы коммитов GitHub и контрольные суммы перечислены в [studies.json](studies.json). Опись главной папки находится в [SHA256SUMS](SHA256SUMS).
- [H20-E](EQUAL.md) использует неизменённые кодировщик графа H19 и веса H20. Отдельно обучаются только две сети выбора адреса. [Два запуска](equal-replay.log) дали одинаковые 38 массивов и итоговый JSON. В этом же журнале сверены 44 входных массива H20-P. В [summary.json](equal/summary.json) у бюджетного сравнения порядок q1, q2, q3. В переносе кодировщика сначала приведён G, затем G+F. Тройки в полях gain и address_gain содержат среднюю парную разность в пользу предлагаемого варианта и нижнюю и верхнюю границы обычного 95% интервала.
