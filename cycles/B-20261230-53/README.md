# B-20261230-53. Независимая проверка в пределах 32 проб

[Отчёт](decision.md) · [Распределение проб](results/roles.png) · [№ 53](protocol.md) · [№ 53А](matched.md) · [№ 53Б](joint.md)

## Хронология

- [9482fea](https://github.com/Mitronomik/IPVP/commit/9482fead1a7b08e665b40dec4b9ade958e60c443) · протокол и группы.
- [c2ccf9b](https://github.com/Mitronomik/IPVP/commit/c2ccf9bd647c77b8b94d84d25ba30bfd418b1289) · алгоритм до обучения.
- [3e97246](https://github.com/Mitronomik/IPVP/commit/3e97246410f3b35e5b264d5af6de92073e33015c) · исходные веса и журналы.
- [6f9875b](https://github.com/Mitronomik/IPVP/commit/6f9875bd3f9f4d90a02d586e89d9760a59844ff3) · результаты и регистрация № 53А.
- [8fe45c5](https://github.com/Mitronomik/IPVP/commit/8fe45c50837137be1a4b8f6f99abec48fb7e78e1) · веса № 53А.
- [eef0dac](https://github.com/Mitronomik/IPVP/commit/eef0dacaa9a2fbfe2bdef0f73140bf491265a839) · итоги № 53А и регистрация № 53Б.
- [a254943](https://github.com/Mitronomik/IPVP/commit/a254943246e37aa043d6b10347ba7bccfafde130) · веса № 53Б.

## Воспроизведение

Работать в отдельной копии репозитория из этой папки. Нужны [№ 52А](../B-20261230-52/README.md) и его зависимости, включая исходные сети № 47. Использованы Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8. Не отключать проверки Python. Команда replay повторяет обучение и проверяет метаданные и байты каждого массива. Первичные архивы получены через fit вместо replay при пустых папках artifacts. Расчёт таблиц, проверки и рисунок обновляют производные файлы.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 src/run53.py replay 5
python3 src/score53.py
python3 src/diagnose53.py
python3 src/run53.py replay 5 A
python3 src/score53.py A
python3 src/run53.py replay 5 B
python3 src/score53.py B
python3 tests/check53.py
python3 src/figure53.py
```

[Замер времени](src/time53.py) запускается отдельно и обновляет audit/timing.csv. Время зависит от машины. Для проверки неизменности всей поставки до пересчёта запустить `python3 tools/verify.py` из корня полной копии.

## Данные

Одинаковая структура в текущей папке, [A](A/) и [B](B/). Состав групп в [cohort.csv](audit/cohort.csv). Для сопоставления использовать seed. Сетка истории обучения 4, 8, 16, 24, 32, 48. Потоки 520 и 521 воспроизводят покупки, 530 и 531 упорядочивают результаты, 532 управляет поиском, 534 формирует внешний тест.

- [artifacts](artifacts/) содержит 24 архива на вариант. Внутри метаданные, параметры, траектории поиска, контроль без отложенной связи, маски, отпечатки входов и состояние модуля расходов.
- [audit](audit/) содержит журналы fit, replay и score. [Проверки](tests/check53.py) охватывают общие эпизоды, бюджет, формулы № 52А, полный перебор при шести позициях, маски и [вмешательства](results/intervention.csv). [Журнал проверок](audit/check.log) общий.
- [roles.csv](results/roles.csv) показывает роли в одной перестановке. D означает решение, V проверку, звёздочка обе роли, X свободную позицию. [gates.csv](results/gates.csv) показывает прохождение критериев. Столбец separate включает требование использовать весь блок.
- [lines.csv](results/lines.csv) содержит показатели по линиям, [intervals.csv](results/intervals.csv) средние и 95% интервалы, [bias.csv](results/bias.csv) условные смещения по размерам истории.
- [test.csv.gz](results/test.csv.gz) содержит среднее число блоков, ожидаемый и наблюдаемый прирост, отпечатки эпизодов и решений по цене и размеру истории. Сырые события восстанавливаются детерминированно.
- [shapes.csv](A/results/shapes.csv) содержит результаты перебора для исходной цели. [Код поиска](src/agent53.py), [дополнительные цели](src/matched53.py) и [внешняя оценка](src/score53.py) разделены.
