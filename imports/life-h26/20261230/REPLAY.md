# Повтор Life-H26

Из полного клона с объектами всех веток следуйте [общей инструкции](https://github.com/Mitronomik/IPVP/blob/main/parallel/20261230/round-26/REPLAY.md) для извлечения каталогов. Нужны данные D-choice из 057ba537, программы H21, H22 и [замороженный H25](https://github.com/Mitronomik/IPVP/tree/1c92518691aa3c348f81e044755fb5ff92381650/imports/life-h25/20261230), включая физические старты. Сверяем SHA-256 кода и весов, запрещаем совпадающие старты с обучением и проверкой H25. Python 3.12.10, NumPy 2.1.3, SciPy 1.15.3, PyTorch 2.6.0 CPU для аудита.

Из папки исследования с заданными путями и новым каталогом OUT выполните

```sh
export KMP_USE_SHM=0 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B life26.py "$choice" "$life21" "$life22" "$life25" "$OUT"
python3 -B audit26.py "$OUT"
python3 -B physics26.py "$OUT"
python3 -B -m unittest -q
```

Команда python3 -B tables.py пересоздаёт производные CSV из соседней папки results. Для проверки первичных данных без нового запуска укажите results как аргумент каждой из двух независимых проверок. Общий повтор сравнивает значения, формы и типы массивов, а также JSON.

После отключения рабочего компьютера опубликованы таблицы из сохранённого JSON. Обновлённый экспортёр таблиц не запускался в исходной среде. Аудиты, основной расчёт и его повтор выполнены до отключения.
