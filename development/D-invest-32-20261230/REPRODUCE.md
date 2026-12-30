# D-invest-32 · Воспроизведение

Расчёт выполнен на CPU в CPython 3.12.16 и NumPy 2.3.5. Для рисунка использован Matplotlib 3.10.8. Проверки требуют запуска без флага оптимизации Python. Использованы соседние каталоги D-invest-29 и D-invest-31 в том же дереве Git. [ORIGIN.sha256](ORIGIN.sha256) фиксирует входные файлы. Сокращения invest29 и invest31 разрешаются функцией sibling в world.py.

## Хронология

| Что сохранено | Commit |
|---|---|
| План до обучения | [319da563](https://github.com/Mitronomik/IPVP/commit/319da563615f0c6d9a78617d829c29c6afc5137d) |
| Реализация, обучение, правила экзамена, веса и LOCK до тестовых блоков | [9d1bc118](https://github.com/Mitronomik/IPVP/commit/9d1bc1180de371095631c2ad7fb6f3d483b8d739) |
| Все основные результаты, перенос и отрицательные исходы | [32222ea3](https://github.com/Mitronomik/IPVP/commit/32222ea3531c10eaafd3a18c5c3fda4f3e635159) |
| Проверка расчётов, анализ подгрупп и отдельный план чувствительности до подстановок | [450ca974](https://github.com/Mitronomik/IPVP/commit/450ca974eab406ac39809cd2c535a2ccb8e5c3b7) |

## Проверка существующих файлов

Выполнить из каталога опыта. Первая команда проверяет манифест поставки. Вторая сверяет также входы из других опытов и файлы, зафиксированные до экзамена. Последующие команды используют сохранённые массивы без обучения.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 tools/verify.py
python3 -B -c "from world import check; check('LOCK.sha256')"
python3 -B audit_train.py
python3 -B audit.py
```

[Проверка обучения](audit_train.log) охватывает все 98 304 выплаты. Численная проверка 638 производных на мини-примере дала максимальное расхождение 2,40 × 10⁻¹¹ или меньше ([журнал](fit.log)). Для [проверки экзамена](audit.log) другой код выполняет обычный план с двумя регистрами, пересчитывает GRU через einsum и тождество с tanh, сверяет решения и метрики. Проверено 1 520 640 действий с учётом всех контролей и повторяющихся действий и 2 640 строк профилей. Расхождение оценок GRU до 3,33 × 10⁻¹³ при границе 10⁻¹⁰, все решения совпали. [Проверка подстановок](sensitivity.log) охватила 69 120 сочетаний пары и старта по двум значениям F. Максимальное расхождение менее 3,97 × 10⁻¹³. Это программная самопроверка с общими компонентами чтения данных, внешней рецензии не было.

## Повтор в пустой временной папке

Пример для Bash, GNU sha256sum и прежнего окружения. Запись архивов и таблиц исключает перезапись. Последняя проверка требует точного совпадения текстовых результатов. Другая реализация BLAS может изменить последние разряды или траекторию обучения. При расхождении нужно сохранить обе версии.

```bash
set -e
origin="$PWD"
tmp=$(mktemp -d)
mkdir -p "$tmp/run/raw" "$tmp/run/results"
for i in 29 31
do
  src="../D-invest-$i-20261230"
  if [ ! -d "$src" ]
  then
    src="../invest$i"
  fi
  ln -s "$(cd "$src" && pwd)" "$tmp/invest$i"
done
cp *.py PROTOCOL.md ORIGIN.sha256 "$tmp/run/"
cd "$tmp/run"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B world.py
python3 -B learn.py
python3 -B audit_train.py
sha256sum PROTOCOL.md ORIGIN.sha256 world.py learn.py exam.py analyze.py audit_train.py raw/*.npz > LOCK.sha256
python3 -B exam.py
python3 -B analyze.py
python3 -B audit.py
python3 -B diagnostics.py
python3 -B sensitivity.py
python3 -B plot.py
for f in results/*.csv results/decision.json
do
  cmp "$f" "$origin/$f"
done
```

## Архивы NumPy и таблицы

Открывать через numpy.load с allow_pickle=False. Блоки 1701–1712. Порядок стартов 11, 23, 37, 41, 53. Порядок ветвей — закрытая, временная. Варианты действия 0 ждать, 1 оплатить. pay2 содержит удвоенные выплаты.

- raw/trainL.npz при L = 8, 12, 16. По 32 768 строк. Индексы старой сети s и истории h, пауза d, запрос q, индексы оценок ids и адреса src формы [n,L], одно действие action и pay2. Значения F восстанавливаются по таблице D29 функцией signal. Позиция h=0 исключена. Архив не содержит разметки или второй выплаты.
- raw/fitSEED.npz. Путь параметров path[13,638] от инициализации до конца каждой эпохи, loss и order формы [12,384] с потерями и порядком групп пакетов. Внутренние перестановки воспроизводятся по каналу 3 в learn.py.
- raw/BLOCK.npz. Префиксы Main8_, Main12_, Main16_, Long3232_, Long6464_, Ordered12_. Кроме общих s,h,d,q,ids сохранены src[2,n,L], bits[n,2], first[2,n] с номером первого открытия цели от 1 или нулём при его отсутствии. Выходы pred[5,5,2,n,2] имеют оси метод, старт, ветвь, пара, действие. Порядок методов Full, First4, NoScore, NoSource, Rename. v31[5,n,6] хранит прогнозы D31. act и pay2 формы [11,5,2,n] включают также Swap, D31, Clock10, Always, Never, Rule в таком порядке.
- raw/probeBLOCK.npz. Те же префиксы без завершающего подчёркивания. Оси подстановка (+0,05 или +1), старт, ветвь, пара, действие.
- results/profiles.csv содержит показатели каждой политики в каждом блоке и старте. pair и reversed — обе верны и обе ошибочны, both и neither — обе покупки и оба отказа. extra_cost и cost_of_missing условны по соответствующей ветви. regret усредняет эти потери поровну. per_seed.csv и summary.csv содержат средние, lengths.csv и positions.csv разбивают результат по длине и позиции. В tests.csv столбцы s11…s53 содержат ориентированные разности с порогами или контролями.
- results/conditional.csv содержит описательные подгруппы. Для positive_strength заданы левые границы 0, 0,1, 0,25, 0,5, 1 и 2, индексы 0–5. results/sensitivity.csv сохраняет переходы от слабого к сильному прогнозу, stop означает отказ после покупки, start обратный переход. В probe_summary.csv поля length и n являются средними по строкам группировки. Для Main это 12 и 128, объём панели равен 12 × 3 × 128 пар. В каждой иной панели 12 × 256 пар. Раздельные значения по длинам в probe_lengths.csv.
